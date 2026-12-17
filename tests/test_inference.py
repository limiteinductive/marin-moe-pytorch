"""Next-token inference must not see later tokens or other packed documents."""

from dataclasses import replace

import pytest
import torch
from torch.nn import functional as F

from marin_moe.config import GrugMoeConfig, RouterConfig
from marin_moe.model import GrugMoeModel, cast_training_storage
from marin_moe.packing import TokenMetadata
from scripts.check_kl import check_prefixes

from .bitwise import assert_bitwise


def test_reference_prefixes_have_zero_kl():
    config = replace(GrugMoeConfig.smoke(backend="reference"), L=2, sliding_window=3)
    model = GrugMoeModel(config, seed=42).eval()
    result = check_prefixes(model, [[1, 8, 2], [1, 3, 7, 5, 6, 2]])
    assert result.pop("predictions") == 7
    assert all(v == 0 for v in result.values())
    assert not model.training


def test_prefix_check_catches_an_inference_only_error():
    model = GrugMoeModel(GrugMoeConfig.smoke(backend="reference"), seed=42)

    def corrupt(module, args, out):
        if not module.training:
            out[..., 0] += 3

    handle = model.register_forward_hook(corrupt)
    result = check_prefixes(model, [[1, 3, 7, 2]])
    handle.remove()
    assert result["different_logits_rows"] == 3
    assert result["max_kl_nats"] > 0.1
    assert result["different_routes"] == 0
    assert model.training


def test_prefix_check_detects_an_expert_order_change():
    model = GrugMoeModel(GrugMoeConfig.smoke(backend="reference"), seed=42)

    def swap_experts(module, args, out):
        if not module.training:
            out.dispatch_ids = out.dispatch_ids.flip(-1)
            out.weights = out.weights.flip(-1)

    handle = model.layers[0].router.register_forward_hook(swap_experts)
    result = check_prefixes(model, [[1, 7, 3, 2]])
    handle.remove()
    assert result["different_routes"] == 3


@pytest.mark.skipif(not torch.cuda.is_available(), reason="Requires CUDA")
def test_cuda_inference_uses_the_training_projection():
    if not torch.cuda.is_bf16_supported():
        pytest.skip("Requires BF16")
    config = GrugMoeConfig(
        d=256, L=2, n_heads=2, vocab_size=512, bs=1, router=RouterConfig(N=8)
    )
    model = cast_training_storage(GrugMoeModel(config, seed=42).cuda(), torch.bfloat16)
    ids = torch.arange(32, device="cuda").view(1, -1)
    m = TokenMetadata.from_cu_seqlens(torch.tensor([0, 32], device="cuda"), 32, True)
    targets = ids.roll(-1, dims=1)
    targets[0, -1] = -100
    loss = model(ids, m, targets=targets).nll
    logits = model.eval()(ids, m)
    assert_bitwise(loss, F.cross_entropy(logits[0], targets[0], reduction="sum"))


def test_sampled_prefixes_include_the_last_prediction_of_each_document():
    model = GrugMoeModel(GrugMoeConfig.smoke(backend="reference"), seed=18)
    docs = [[1, 3, 4, 2], [1, 9, 6, 8, 4, 2]]
    result = check_prefixes(model, docs, lengths={1, 3})
    assert result["predictions"] == 5
    assert not result["different_logits_rows"] and not result["different_routes"]


def test_reference_prefixes_compare_bf16_predictions_with_fp32_ce_inputs():
    cfg = GrugMoeConfig.smoke(backend="reference")
    model = GrugMoeModel(cfg, seed=42).bfloat16()
    assert model.output_proj.dtype == torch.bfloat16
    result = check_prefixes(model, [[1, 7, 3, 2]])
    assert result["predictions"] == 3
    assert result["different_logits_rows"] == result["different_routes"] == 0
