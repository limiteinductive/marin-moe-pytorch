"""Vocabulary loss and both gradients must survive changes to the fast path."""

import pytest
import torch

from marin_moe.kernels import norms

from .bitwise import assert_bitwise


def test_chunked_loss_with_ignored_rows():
    torch.manual_seed(12)
    hidden = torch.randn(7, 16, requires_grad=True)
    weight = torch.randn(33, 16, requires_grad=True)
    targets = torch.tensor([-100, -100, -100, 32, -100, 0, 4])
    actual = norms.chunked_nll(hidden, weight, targets, chunk_size=3)
    expected = torch.nn.functional.cross_entropy(
        hidden @ weight.T, targets, reduction="sum"
    )
    torch.testing.assert_close(actual, expected)
    grads = torch.autograd.grad(actual, (hidden, weight))
    ref = torch.autograd.grad(expected, (hidden, weight))
    for a, b in zip(grads, ref):
        torch.testing.assert_close(a, b)
    assert not grads[0][:3].any()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="Requires CUDA")
def test_fused_logit_gradient_is_bitwise_eager(monkeypatch):
    if norms.triton is None or not torch.cuda.is_bf16_supported():
        pytest.skip("Requires Triton and BF16")
    torch.manual_seed(19)
    # Include a short last vocabulary tile, a completely ignored chunk,
    # the first and last labels, and a short last chunk of tokens.
    x = torch.randn(35, 128, device="cuda", dtype=torch.bfloat16)
    w = torch.randn(2051, 128, device="cuda", dtype=torch.float32) * 0.1
    y = torch.randint(2051, (35,), device="cuda")
    y[:16] = -100
    y[16:19] = torch.tensor([0, 2050, -100], device="cuda")
    scale = torch.tensor(-1 / 7919, device="cuda")
    probs = (x.float() @ w.T).softmax(-1)

    def run():
        grad = norms._logit_gradient(probs.clone(), y, scale, True)
        loss = norms.chunked_nll(x.requires_grad_(), w.requires_grad_(), y, 16)
        return grad, loss, *torch.autograd.grad(loss, (x, w), scale)

    fused = run()
    monkeypatch.setattr(norms, "triton", None)
    assert_bitwise(fused, run())


def test_chunked_loss_backward_ignores_outer_cpu_autocast():
    torch.manual_seed(37)
    h = torch.randn(11, 16, requires_grad=True)
    w = torch.randn(32, 16, requires_grad=True)
    targets = torch.arange(11)

    def grads():
        return torch.autograd.grad(norms.chunked_nll(h, w, targets), (h, w))

    expected = grads()
    with torch.autocast("cpu", dtype=torch.bfloat16):
        assert_bitwise(grads(), expected)
