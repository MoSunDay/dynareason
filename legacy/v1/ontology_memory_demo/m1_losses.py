"""Balanced relation losses and hardest-wrong-relation margins for M1."""

import torch
import torch.nn.functional as F

from model import reader_query, writer_key, writer_value


def balanced_group_mean(values, relations, world_ids=None):
    """Average each observed world x relation group, then average groups equally.

    This deliberately does not replace missing groups with zeros. The M1 batch
    generator covers every relation; this function also remains useful for small
    arbitrary batches and is deterministic on CPU and GPU.
    """
    if values.ndim != 1 or relations.ndim != 1:
        raise ValueError("values and relations must be one-dimensional")
    if values.shape[0] != relations.shape[0] or values.shape[0] == 0:
        raise ValueError("values and relations must have the same nonzero size")
    if world_ids is None:
        world_ids = torch.zeros_like(relations)
    if world_ids.ndim != 1 or world_ids.shape != relations.shape:
        raise ValueError("world_ids must have the same shape as relations")
    group_count = relations.max() + 1
    group_ids = world_ids * group_count.clamp_min(1) + relations
    unique_ids, inv = torch.unique(group_ids, sorted=True, return_inverse=True)
    sums = torch.zeros(unique_ids.shape[0], dtype=values.dtype, device=values.device)
    counts = torch.zeros_like(sums)
    sums.scatter_add_(0, inv, values)
    counts.scatter_add_(0, inv, torch.ones_like(values))
    return (sums / counts).mean()


def hard_negative_stats(logits, targets, valid_mask=None):
    """Return correct/hardest-other logits, margin, and hard relation indices."""
    if logits.ndim != 2 or targets.ndim != 1:
        raise ValueError("expected logits [batch, choices] and targets [batch]")
    if logits.shape[0] != targets.shape[0] or logits.shape[1] < 2:
        raise ValueError("hard negatives require matching rows and two choices")
    negatives = logits.clone()
    negatives = negatives.scatter(
        1, targets.unsqueeze(1), torch.full_like(targets.unsqueeze(1), -torch.inf,
                                                dtype=logits.dtype)
    )
    if valid_mask is not None:
        if valid_mask.shape != logits.shape:
            raise ValueError("valid_mask must have the same shape as logits")
        negatives = negatives.masked_fill(~valid_mask, -torch.inf)
    hard, hard_index = negatives.max(dim=-1)
    correct = logits.gather(1, targets.unsqueeze(1)).squeeze(1)
    if not bool(torch.isfinite(hard).all()):
        raise ValueError("every row needs at least one valid hard negative")
    return {
        "correct": correct,
        "hard_negative": hard,
        "hard_negative_index": hard_index,
        "margin": correct - hard,
    }


def hard_negative_margin_loss(logits, targets, minimum_margin, valid_mask=None):
    """Per-row hinge loss: zero only at or above the requested logit margin."""
    stats = hard_negative_stats(logits, targets, valid_mask)
    return F.relu(float(minimum_margin) - stats["margin"])


def read_value_logits(read_output, object_values):
    """Decode a soft read by cosine similarity to every possible object value.

    Unlike slot-local scoring, the target is an entity id in the global object
    vocabulary. Both arguments remain differentiable, including writer_value.
    """
    if read_output.ndim != 2 or object_values.ndim != 2:
        raise ValueError("read_output and object_values must be matrices")
    if read_output.shape[1] != object_values.shape[1] or object_values.shape[0] < 2:
        raise ValueError("value decoding needs a shared dimension and two objects")
    reads = F.normalize(read_output, dim=-1)
    values = F.normalize(object_values, dim=-1)
    scale = read_output.shape[-1] ** 0.5
    return scale * torch.matmul(reads, values.transpose(0, 1))


def value_read_logits(hop, memory, params):
    """Score a hop's soft value against writer_value for every world entity."""
    object_values = writer_value(memory["entity_vectors"], params)
    return read_value_logits(hop["output"], object_values)


def slot_object_logits(hop, memory, current):
    """Retain the old slot-local value diagnostic (not the M1 object target)."""
    safe_current = current.clamp_min(0)
    values = memory["values"][safe_current]
    mask = memory["mask"][safe_current] & (current >= 0).unsqueeze(1)
    logits = (values * hop["output"].unsqueeze(1)).sum(dim=-1)
    logits = logits / (values.shape[-1] ** 0.5)
    return logits.masked_fill(~mask, -1e4), mask


def relation_auxiliary_losses(hop, memory, params, current, relation, config):
    """Build slot, global value-read, and relation-hard-negative losses."""
    prefix, world_ids = config["prefix"], config.get("world_ids")
    valid_mask = memory["mask"][current.clamp_min(0)] & (current >= 0).unsqueeze(1)
    slot_per_row = F.cross_entropy(hop["logits"], relation, reduction="none")
    target_objects = memory["object_ids"][current.clamp_min(0), relation]
    object_per_row = F.cross_entropy(
        value_read_logits(hop, memory, params), target_objects, reduction="none"
    )
    # Keep the former slot-local objective visible for diagnostics and replay
    # comparisons, but do not mistake it for global object supervision.
    slot_logits, _ = slot_object_logits(hop, memory, current)
    slot_object_per_row = F.cross_entropy(slot_logits, relation, reduction="none")
    stats = hard_negative_stats(hop["logits"], relation, valid_mask)
    margin_per_row = F.relu(float(config["minimum_margin"]) - stats["margin"])
    balanced = lambda rows: balanced_group_mean(rows, relation, world_ids)
    return {
        prefix: balanced(slot_per_row),
        prefix + "_slot": balanced(slot_per_row),
        prefix + "_object": balanced(object_per_row),
        prefix + "_slot_object": balanced(slot_object_per_row),
        prefix + "_hard_negative": balanced(margin_per_row),
        prefix + "_hard_margin_min": stats["margin"].min(),
        prefix + "_hard_margin_mean": stats["margin"].mean(),
    }


def relation_isotropy_loss(entity_vectors, params, probe_count=64, seed=None):
    """Symmetric full-sphere contrastive loss over random unit relation directions.

    Eliminates anisotropic blind cones in writer_key/reader_query when each
    training world only contrasts R=8 competing relations.
    """
    dim = int(entity_vectors.shape[-1])
    count = int(probe_count)
    if count < 2:
        raise ValueError("probe_count must be at least two")
    gen = torch.Generator(device="cpu")
    if seed is not None:
        gen.manual_seed(int(seed))
    raw_rel = torch.randn((count, dim), generator=gen, dtype=entity_vectors.dtype)
    rel = F.normalize(raw_rel, dim=-1).to(entity_vectors.device)
    ent_idx = int(torch.randint(0, entity_vectors.shape[0], (1,), generator=gen).item())
    ent = entity_vectors[ent_idx:ent_idx + 1].expand(count, -1)
    queries = reader_query(ent, rel, params)
    keys = writer_key(ent, rel, params)
    logits = torch.matmul(queries, keys.transpose(0, 1)) / (dim ** 0.5)
    targets = torch.arange(count, device=entity_vectors.device)
    return 0.5 * (F.cross_entropy(logits, targets) + F.cross_entropy(logits.T, targets))
