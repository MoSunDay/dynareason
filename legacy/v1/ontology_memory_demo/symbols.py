"""Hash-addressed, non-learned symbol embeddings."""

import hashlib

import torch


def symbol_name(split, kind, index, world_id=None):
    """Create a reproducible name, scoped to a world when an id is supplied."""
    scope = split if world_id is None else "%s|world|%s" % (split, world_id)
    text = "%s|%s|%d" % (scope, kind, index)
    digest = hashlib.blake2b(text.encode("ascii"), digest_size=10).hexdigest()
    suffix = "" if world_id is None else "_w%s" % world_id
    return "%s_%s%s_%s_%d" % (kind[0], split, suffix, digest, index)


def hash_vector(name, dim, device="cpu"):
    """Hash a name to a local RNG, then to a fixed unit vector."""
    digest = hashlib.blake2b(name.encode("ascii"), digest_size=16).digest()
    seed = int.from_bytes(digest[:8], "little", signed=False)
    generator = torch.Generator(device="cpu")
    generator.manual_seed(seed)
    vector = torch.randn(dim, generator=generator, dtype=torch.float32)
    vector = vector / vector.norm().clamp_min(1e-12)
    return vector.to(device)


def symbol_matrix(names, dim, cache=None, device="cpu"):
    """Explicit cache: keys include the device, values are constant tensors."""
    if cache is None:
        cache = {}
    vectors = []
    for name in names:
        key = (name, dim, str(device))
        if key not in cache:
            cache[key] = hash_vector(name, dim, device)
        vectors.append(cache[key])
    return torch.stack(vectors, dim=0)
