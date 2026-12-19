"""Checkpoint, hashing, JSON, and device utilities."""

import hashlib
import json
import os
import random

import torch

from model import freeze_params


def resolve_device(requested="auto"):
    if requested == "auto":
        return "cuda" if torch.cuda.is_available() else "cpu"
    if requested.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is unavailable")
    return requested


def seed_everything(seed):
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def save_checkpoint(path, params, config, step):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    payload = {
        "params": {name: value.detach().cpu() for name, value in params.items()},
        "config": dict(config),
        "step": int(step),
        "format": "functional-ontology-memory-v1",
    }
    torch.save(payload, path)


def load_checkpoint(path, device):
    payload = torch.load(path, map_location=device, weights_only=False)
    params = {
        name: torch.nn.Parameter(value.to(device), requires_grad=False)
        for name, value in payload["params"].items()
    }
    return freeze_params(params), dict(payload["config"]), int(payload["step"])


def source_tree_sha256(root=None):
    """Hash source paths and bytes, excluding generated artifacts and caches."""
    root = os.path.dirname(os.path.abspath(__file__)) if root is None else root
    paths = []
    for current, directories, files in os.walk(root):
        directories[:] = sorted(
            name for name in directories if name not in ("artifacts", "__pycache__")
        )
        for filename in files:
            if filename.endswith(".py") or filename == "requirements.txt":
                path = os.path.join(current, filename)
                paths.append(os.path.relpath(path, root).replace(os.sep, "/"))
    digest = hashlib.sha256()
    for name in sorted(paths):
        encoded = name.encode("utf-8")
        with open(os.path.join(root, name), "rb") as handle:
            content = handle.read()
        digest.update(len(encoded).to_bytes(4, "big"))
        digest.update(encoded)
        digest.update(len(content).to_bytes(8, "big"))
        digest.update(content)
    return digest.hexdigest()


def parameter_sha256(params):
    digest = hashlib.sha256()
    for name in sorted(params):
        value = params[name].detach().cpu().contiguous()
        digest.update(name.encode("ascii"))
        digest.update(str(value.dtype).encode("ascii"))
        digest.update(str(tuple(value.shape)).encode("ascii"))
        digest.update(bytes(value.view(torch.uint8).reshape(-1).tolist()))
    return digest.hexdigest()


def write_json(path, value):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as handle:
        json.dump(value, handle, indent=2, sort_keys=True)
        handle.write("\n")
