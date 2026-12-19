"""A functional parameter dict; there are no modules or classes."""

import math

import torch
import torch.nn.functional as F


def _weight(shape, generator, device):
    fan_in = shape[1]
    data = torch.randn(shape, generator=generator, dtype=torch.float32)
    data = data * math.sqrt(2.0 / fan_in)
    return torch.nn.Parameter(data.to(device))


def _bias(size, device):
    return torch.nn.Parameter(torch.zeros(size, device=device))


def init_params(dim=64, hidden=128, seed=1234, device="cpu"):
    generator = torch.Generator(device="cpu")
    generator.manual_seed(int(seed))
    params = {}
    for prefix, inputs, outputs in (
        ("writer_key", 2 * dim, dim),
        ("writer_value", dim, dim),
        ("reader_query", 2 * dim, dim),
    ):
        params[prefix + ".w1"] = _weight((hidden, inputs), generator, device)
        params[prefix + ".b1"] = _bias(hidden, device)
        params[prefix + ".w2"] = _weight((outputs, hidden), generator, device)
        params[prefix + ".b2"] = _bias(outputs, device)
    return params


def mlp(x, params, prefix):
    hidden = F.linear(x, params[prefix + ".w1"], params[prefix + ".b1"])
    hidden = F.gelu(hidden)
    return F.linear(hidden, params[prefix + ".w2"], params[prefix + ".b2"])


def writer_key(subject_vectors, relation_vectors, params):
    return mlp(torch.cat((subject_vectors, relation_vectors), dim=-1), params, "writer_key")


def writer_value(object_vectors, params):
    return mlp(object_vectors, params, "writer_value")


def reader_query(current_vectors, relation_vectors, params):
    return mlp(torch.cat((current_vectors, relation_vectors), dim=-1), params, "reader_query")


def freeze_params(params):
    for value in params.values():
        value.requires_grad_(False)
    return params
