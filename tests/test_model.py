from dataclasses import replace

import pytest
import torch
from torch.nn import functional as F

from marin_moe.config import GrugMoeConfig, RouterConfig
from marin_moe.distributed import histogram_quantile
from marin_moe.model import GrugMoeModel, cast_training_storage
from marin_moe.optimizer import build_optimizer, set_schedule
from marin_moe.packing import TokenMetadata
from marin_moe.router import MarinQBRouter

from .bitwise import assert_bitwise


@pytest.mark.parametrize(
    "rung, width, layers, batch, steps, heads, kv_heads",
    [
        (1, 512, 6, 32, 10980, 4, 1),
        (2, 768, 8, 64, 16875, 6, 1),
        (3, 1024, 11, 128, 16080, 8, 2),
        (4, 1280, 13, 256, 14325, 10, 2),
    ],
)
def test_may_ladder(rung, width, layers, batch, steps, heads, kv_heads):
    # The four reference runs from Marin issue #6074. Check full-size shapes
    # without allocating the expert weights.
    config = GrugMoeConfig.rung(rung)
    assert (config.bs, config.steps, config.seq_len) == (batch, steps, 4096)
    assert (config.router.N, config.router.k_bar) == (256, 4)
    assert (config.n_heads, config.n_kv_heads, config.head_dim) == (
        heads,
        kv_heads,
        128,
    )
    with torch.device("meta"):
        model = GrugMoeModel(config, seed=42)
    assert len(model.layers) == layers
    assert model.layers[0].w_gate_up.shape == (256, 2, width // 2, width)
    assert model.output_proj.shape == (128256, width)


def test_width_fork_resizes_default_experts_and_respects_overrides():
    wider = replace(GrugMoeConfig.rung(1), d=1024)
    custom = replace(wider, d_ff_routed=192, d_ff_shared=768)
    with torch.device("meta"):
        standard = GrugMoeModel(wider).layers[0]
        override = GrugMoeModel(custom).layers[0]
    assert standard.w_gate_up.shape == (256, 2, 512, 1024)
    assert standard.shared.w_gate.shape == (1024, 1024)
    assert override.w_gate_up.shape == (256, 2, 192, 1024)
    assert override.shared.w_gate.shape == (768, 1024)


def test_seeded_model_geometry():
    config = replace(GrugMoeConfig.smoke(), router=RouterConfig(N=8))
    rng = torch.random.get_rng_state()
    model = GrugMoeModel(config, seed=13)
    assert torch.equal(torch.random.get_rng_state(), rng)
    repeat = GrugMoeModel(config, seed=13)
    assert_bitwise(model.state_dict(), repeat.state_dict())
    assert model.layers[0].router.W_R.shape == (8, 16)
    assert model.layers[0].w_gate_up.shape == (8, 2, 8, 16)
    assert model.layers[0].w_down.shape == (8, 16, 8)


def test_qb_selection_weights_and_update():
    router = MarinQBRouter(d=1, config=RouterConfig(N=5), seed=1)
    with torch.no_grad():
        router.W_R.copy_(torch.tensor([[0.5], [0.5], [1.0], [1.0], [-1.0]]))
        router.router_bias[-1] = 3
    metadata = TokenMetadata.from_cu_seqlens(torch.tensor([0, 2]), 3, True)
    out = router(torch.tensor([[1.0], [2.0], [16.0]]), metadata)
    # The bias selects expert 4, but its weight uses its original score.
    assert out.dispatch_ids[0].tolist() == [4, 2, 3, 0]
    expected = out.scores[0, out.dispatch_ids[0]].sigmoid()
    torch.testing.assert_close(out.weights[0], 2.5 * expected / expected.sum())
    assert out.dispatch_ids[-1].tolist() == [-1] * 4
    assert (out.dispatch_ids >= 0).sum() == 8
    assert not out.weights[-1].any()
    with pytest.raises(ValueError, match="one router score"):
        router.update(out.scores[:-1], metadata.is_valid)
    router.update(out.scores, metadata.is_valid)
    assert router.steps.item() == 1
    torch.testing.assert_close(
        router.router_bias.mean(), torch.tensor(0.0), atol=1e-7, rtol=0
    )


def test_histogram_cutoffs_at_ties_and_bin_edges():
    # Four bins over [0, 16], each refined into four unit intervals.
    # The cutoff is halfway between the second and third largest bin centers.
    rows = torch.tensor(
        [
            [0.0, 0.0, 0.0, 3.0],
            [7.0, 8.0, 4.0, 3.0],
            [8.0, 8.0, 5.0, 3.0],
            [16.0, 16.0, 16.0, 3.0],
        ]
    )
    cutoff, count = histogram_quantile(rows, rate=0.5, num_bins=4)
    assert count == 4
    assert_bitwise(cutoff, torch.tensor([8.0, 8.5, 5.0, 3.0]))


@pytest.mark.parametrize("backend", ["reference", "auto"])
def test_training_forward_and_optimizer(backend):
    config = GrugMoeConfig.smoke(backend=backend)
    model = cast_training_storage(GrugMoeModel(config, seed=5), torch.bfloat16)
    ids = torch.tensor([[1, 8, 2, 1, 14, 2, -1, -1]])
    m = TokenMetadata.from_cu_seqlens(torch.tensor([0, 3, 6]), 8, True)
    targets = torch.tensor([[8, 2, -100, 14, 2, -100, -100, -100]])

    out = model(ids, m, targets=targets)
    assert_bitwise(model(ids[0], m, targets=targets[0]).nll, out.nll)
    logits = model(ids, m)
    expected = F.cross_entropy(
        logits.flatten(0, 1).float(), targets[0], reduction="sum"
    )
    torch.testing.assert_close(out.nll, expected)
    assert out.router_scores[0].shape == (*ids.shape, config.router.N)
    assert not out.router_scores[0].requires_grad
    out.nll.backward()
    assert all(
        p.grad is not None and p.grad.isfinite().all() for p in model.parameters()
    )
    assert (
        model.output_proj.dtype
        == model.layers[0].router.router_bias.dtype
        == torch.float32
    )

    optimizer = build_optimizer(model, config)
    before = model.output_proj.detach().clone()
    set_schedule(optimizer, config, 0)
    optimizer.step()
    torch.testing.assert_close(model.output_proj, before, rtol=0, atol=0)
    set_schedule(optimizer, config, 0.1)
    optimizer.step()
    assert not torch.equal(model.output_proj, before)
    assert (
        optimizer.state[model.token_embed.weight]["master_param"].dtype == torch.float32
    )

    # An all-padding microbatch still participates in sharded gradient reduction.
    model.zero_grad(set_to_none=True)
    empty = TokenMetadata.from_cu_seqlens(torch.tensor([0]), 8, [])
    out = model(ids, empty, targets=torch.full_like(targets, -100))
    assert out.nll.item() == 0
    out.nll.backward()
    for parameter in model.parameters():
        assert parameter.grad is not None


@pytest.mark.parametrize("mode", ["exact", "histogram", "auto"])
def test_no_bias_update_if_every_expert_is_selected(mode):
    router = MarinQBRouter(d=8, config=RouterConfig(N=4, k_bar=4), seed=42)
    router.update(torch.ones(3, 4), torch.ones(3, dtype=torch.bool), calibration=mode)
    assert not router.router_bias.any()
    assert router.steps.item() == 0


def test_single_rank_quantile_rounding_and_staggered_quota():
    from marin_moe.router import kth_largest

    router = MarinQBRouter(d=8, config=RouterConfig(N=4, k_bar=1), seed=42)
    gen = torch.Generator().manual_seed(19)
    for step in range(4):
        scores = torch.randn(7, 4, generator=gen)
        residual = router._residual(scores)
        beta = kth_largest(residual, 0.25, step) * 7 / 7
        router.update(scores, torch.ones(7, dtype=torch.bool))
        assert_bitwise(router.router_bias, -(beta - beta.mean()))
