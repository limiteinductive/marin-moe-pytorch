"""Compare training state on the same backend and rank, including signed zeros."""

import struct

import torch
from torch.distributed.tensor import DTensor


def _bytes(x):
    if isinstance(x, DTensor):
        x = x.to_local()
    return x.detach().contiguous().reshape(-1).view(torch.uint8)


def assert_bitwise(actual, expected, path="state"):
    assert type(actual) is type(expected), path
    if isinstance(actual, torch.Tensor):
        assert actual.shape == expected.shape and actual.dtype == expected.dtype, path
        assert torch.equal(_bytes(actual), _bytes(expected)), path
    elif isinstance(actual, dict):
        assert actual.keys() == expected.keys(), path
        for key in actual:
            assert_bitwise(actual[key], expected[key], f"{path}.{key}")
    elif isinstance(actual, (tuple, list)):
        for i, (a, b) in enumerate(zip(actual, expected, strict=True)):
            assert_bitwise(a, b, f"{path}[{i}]")
    elif isinstance(actual, float):
        assert struct.pack("d", actual) == struct.pack("d", expected), path
    else:
        assert actual == expected, path


def assert_training_state(model, optimizer, expected):
    assert_bitwise(model.state_dict(), expected.model.state_dict(), "model")
    assert_bitwise(optimizer.state_dict(), expected.optimizer.state_dict(), "optimizer")
    gradients = {name: p.grad for name, p in model.named_parameters()}
    reference = {name: p.grad for name, p in expected.model.named_parameters()}
    assert_bitwise(gradients, reference, "grad")
