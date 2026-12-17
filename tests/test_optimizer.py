"""Compare optimizer bytes to the original out-of-place FP32 expressions."""

import pytest
import torch

from marin_moe import optimizer
from .bitwise import assert_bitwise


def _orthogonalize(x, bf16=False):
    x = x.float()
    tall = x.shape[-2] > x.shape[-1]
    if tall:
        x = x.mT
    x = x / (x.norm(dim=(-2, -1), keepdim=True) + 1e-8)
    if bf16:
        x = x.bfloat16()
    for a, b, c in (
        (4.0848, -6.8946, 2.9270),
        (3.9505, -6.3029, 2.6377),
        (3.7418, -5.5913, 2.3037),
        (2.8769, -3.1427, 1.2046),
        (2.8366, -3.0525, 1.2012),
    ):
        gram = x @ x.mT
        x = a * x + (b * gram + c * (gram @ gram)) @ x
    x = x.float()
    return x.mT if tall else x


def _reference_step(master, state, kind, grad, lr):
    g = grad.float()
    if kind == "muonh":
        buf = state.setdefault("momentum_buffer", torch.zeros_like(g))
        buf.mul_(0.95).add_(g)
        update = _orthogonalize(g + 0.95 * buf)
    else:
        b1, b2 = 0.9062, 0.999
        m = state.setdefault("exp_avg", torch.zeros_like(g))
        v = state.setdefault("exp_avg_sq", torch.zeros_like(g))
        step = state["step"] = state.get("step", 0) + 1
        m.lerp_(g, 1 - b1)
        v.mul_(b2).addcmul_(g, g, value=1 - b2)
        update = (m / (1 - b1**step)) / (v.sqrt() / (1 - b2**step) ** 0.5 + 1e-8)
    if lr == 0:
        return
    if kind == "adam":
        master.add_(update, alpha=-lr)
        return
    norm = master.norm(dim=(-2, -1), keepdim=True)
    u_norm = update.norm(dim=(-2, -1), keepdim=True).clamp_min(1e-10)
    candidate = master - lr * update * norm / u_norm
    c_norm = candidate.norm(dim=(-2, -1), keepdim=True).clamp_min(1e-10)
    master.copy_(candidate * (norm.clamp_min(1e-10) / c_norm))


@pytest.mark.parametrize("device", ["cpu", "cuda"])
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize(
    "kind,shape",
    [
        ("muonh", (3, 2, 8, 16)),  # gate and up
        ("muonh", (3, 16, 8)),  # down
        ("muonh", (13, 13)),
        ("adamh", (31, 16)),
        ("adam", (17,)),
    ],
)
def test_optimizer_step_matches_original_bytes(kind, shape, dtype, device, monkeypatch):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("Requires CUDA")
    rng = torch.Generator(device=device).manual_seed(28)
    p = torch.nn.Parameter(
        torch.randn(shape, generator=rng, device=device, dtype=dtype)
    )
    opt = optimizer.MarinOptimizer([{"params": [p], "kind": kind}])
    master = p.detach().float().clone()
    state = {} if dtype == torch.float32 else {"master_param": master}

    def unexpected(*args, **kwargs):
        pytest.fail("zero LR must skip orthogonalization and projection")

    for i, lr in enumerate((0.0, 0.013, 0.0, 0.006, 0.002)):
        grad = torch.randn(shape, generator=rng, device=device, dtype=dtype)
        if i < 2:
            grad.fill_(-0.0)
        p.grad = grad.clone()
        opt.param_groups[0]["lr"] = lr
        _reference_step(master, state, kind, grad, lr)
        with monkeypatch.context() as patch:
            if lr == 0:
                patch.setattr(optimizer, "orthogonalize", unexpected)
                patch.setattr(optimizer, "project_update", unexpected)
            opt.step()
        assert_bitwise(p.detach(), master.to(dtype), "parameter")
        assert_bitwise(p.grad, grad, "gradient")
        assert_bitwise(opt.state[p], state, "state")


@pytest.mark.parametrize("bf16", [False, True])
def test_orthogonalize_strided_input_and_backward(bf16):
    # The gathered master/update pair yields a view with gaps between rows.
    pair = torch.randn(17, 22, generator=torch.Generator().manual_seed(42))
    matrix = pair.chunk(2, dim=-1)[1].requires_grad_()
    original = pair.clone()
    expected = _orthogonalize(matrix, bf16)
    with torch.autocast("cpu", dtype=torch.bfloat16):
        actual = optimizer.orthogonalize(matrix, bf16_ns=bf16)
    assert_bitwise(actual, expected)
    assert actual.stride() == expected.stride()
    assert_bitwise(
        torch.autograd.grad(actual.sum(), matrix),
        torch.autograd.grad(expected.sum(), matrix),
    )
    assert_bitwise(pair, original)


@pytest.mark.parametrize("width", [0, 1])
def test_orthogonalize_preserves_degenerate_layout(width):
    matrix = torch.ones(width, 5, 8).transpose(0, 1)
    expected = _orthogonalize(matrix)
    actual = optimizer.orthogonalize(matrix)
    assert actual.stride() == expected.stride()
    assert_bitwise(actual, expected)


def test_wrapping_model_preserves_optimizer_assignments():
    from marin_moe.config import GrugMoeConfig
    from marin_moe.model import GrugMoeModel

    config = GrugMoeConfig.smoke()
    model = GrugMoeModel(config, seed=7)
    model.layers[0].router.budget = torch.nn.Linear(config.d, 2)

    def kinds(module):
        return {
            p: group["kind"]
            for group in optimizer.parameter_groups(module, config)
            for p in group["params"]
        }

    original = kinds(model)
    assert original == kinds(torch.nn.Sequential(model))
    assert original[model.output_proj] == "adamh"
    assert original[model.token_embed.weight] == "adam"
    assert original[model.layers[0].router.budget.weight] == "adam"
    assert original[model.layers[0].w_gate_up] == "muonh"
