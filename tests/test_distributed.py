"""Run two CPU ranks against a shared checkpoint, with no launcher or GPU."""

import sys
from datetime import timedelta

import pytest
import torch
from torch import distributed as dist
from torch.distributed.device_mesh import init_device_mesh

from marin_moe.attention import GrugAttention
from marin_moe.checkpoint import load_model, read_checkpoint_runtime
from marin_moe.config import GrugMoeConfig
from marin_moe.data import PackedDocumentStream
from marin_moe.distributed import CPContext
from marin_moe.packing import TokenMetadata
from marin_moe.train import Trainer

from .bitwise import assert_bitwise, assert_training_state


def _check_resume(mesh, directory):
    config = GrugMoeConfig.smoke(bs=2)

    def trainer():
        # Both ranks read the same rows. Each owns half the sequence.
        stream = PackedDocumentStream(
            {"tiny": [list(range(3, 13)), [3, 4]] * 6},
            seq_len=config.seq_len,
            bos_id=1,
            eos_id=2,
            global_bs=config.bs,
            seed=42,
        )
        return Trainer(
            config,
            stream,
            mesh=mesh,
            cp_context=CPContext(mesh.get_group()),
            micro_batch_size=1,
        )

    original = trainer()
    original.train_step()
    original.save(directory / "step_1")
    saved, runtime = load_model(directory / "step_1", mesh=mesh)
    assert runtime["step"] == 1
    assert_bitwise(saved.state_dict(), original.model.state_dict())
    # A lone reader can inspect weights, but cannot resume rank-local state.
    with pytest.raises(ValueError, match="same world size"):
        read_checkpoint_runtime(directory / "step_1")
    full, _ = load_model(directory / "step_1")
    from torch.distributed.tensor import DTensor

    for name, x in saved.state_dict().items():
        expected_weight = x.full_tensor() if isinstance(x, DTensor) else x
        assert_bitwise(full.state_dict()[name], expected_weight, name)
    expected = original.train_step()

    resumed = trainer()
    resumed.resume(directory / "step_1")
    assert_bitwise(resumed.train_step(), expected)
    assert resumed.stream.state_dict() == original.stream.state_dict()
    assert_training_state(resumed.model, resumed.optimizer, original)


def _check_bad_gradient(mesh, directory):
    config = GrugMoeConfig.smoke(bs=2)
    stream = PackedDocumentStream(
        {"tiny": [[3, 4, 5]] * 6},
        seq_len=config.seq_len,
        bos_id=1,
        eos_id=2,
        rank=dist.get_rank(),
        world_size=2,
        global_bs=2,
    )
    trainer = Trainer(config, stream, mesh=mesh)

    # Corrupt just one local shard after FSDP reduction. The loss stays finite.
    if dist.get_rank() == 1:

        def corrupt(p):
            p.grad.to_local().fill_(float("inf"))

        trainer.model.output_proj.register_post_accumulate_grad_hook(corrupt)
    with pytest.raises(FloatingPointError, match="step 1"):
        trainer.train_step()
    assert trainer.step == 0 and not trainer.optimizer.state


def _check_gradients(mesh, directory):
    config = GrugMoeConfig.smoke(bs=1)

    def stream():
        # A single document crosses the shard boundary.
        return PackedDocumentStream(
            {"doc": [list(range(3, 13))]},
            seq_len=12,
            bos_id=1,
            eos_id=2,
            global_bs=1,
            seed=42,
        )

    full = Trainer(config, stream(), seed=42, storage_dtype=torch.bfloat16)
    split = Trainer(
        config, stream(), seed=42, mesh=mesh, cp_context=CPContext(mesh.get_group())
    )

    # Check the gathered parameters during compute. Their storage is FP32.
    def check_precision(model, inputs):
        assert model.token_embed.weight.dtype == torch.bfloat16
        assert model.output_proj.dtype == torch.float32

    split.model.register_forward_pre_hook(check_precision)
    expected = full.train_step()
    actual = split.train_step()
    assert actual["scored_tokens_step"] == expected["scored_tokens_step"]
    # The output projection catches an incorrect FSDP averaging factor.
    # K and V catch a missing cross-shard gradient from later queries.
    unsharded = dict(full.model.named_parameters())
    sharded = dict(split.model.named_parameters())
    for name in ("output_proj", "layers.0.attention.w_k", "layers.0.attention.w_v"):
        target = unsharded[name].grad.float()
        observed = sharded[name].grad.full_tensor().float()
        # BF16 rounds the split and unsplit reductions differently.
        assert (observed - target).norm() < 0.03 * target.norm(), name


def _check_empty_shard(mesh, directory):
    cp = CPContext(mesh.get_group())
    # Only rank 0 has real queries. Both ranks still have to run K/V backward.
    config = GrugMoeConfig.smoke()
    layer = GrugAttention(config, 0, seed=13)
    metadata = TokenMetadata.from_cu_seqlens(torch.tensor([0, 5]), 12, True)
    start, stop = cp.bounds(12)
    x = torch.randn(1, stop - start, config.d, requires_grad=True)
    y = layer(x, metadata[start:stop], cp_context=cp, global_metadata=metadata)
    y.sum().backward()
    assert x.grad is not None
    if cp.rank == 1:
        assert not y.any() and not x.grad.any()
    else:
        assert y.any() and x.grad.any()


def _run_rank(rank, directory, check):
    torch.set_num_threads(1)
    dist.init_process_group(
        "gloo",
        rank=rank,
        world_size=2,
        init_method=(directory / "store").as_uri(),
        timeout=timedelta(seconds=60),
    )
    try:
        check(init_device_mesh("cpu", (2,)), directory)
    finally:
        dist.destroy_process_group()


@pytest.mark.skipif(not dist.is_gloo_available(), reason="Requires Gloo")
@pytest.mark.parametrize(
    "check",
    [_check_resume, _check_gradients, _check_empty_shard, _check_bad_gradient],
    ids=["bitwise_resume", "unsplit_gradients", "empty_shard", "bad_gradient"],
)
def test_context_parallelism(tmp_path, monkeypatch, check):
    if sys.platform == "darwin":
        monkeypatch.setenv("GLOO_SOCKET_IFNAME", "lo0")
    torch.multiprocessing.spawn(_run_rank, args=(tmp_path, check), nprocs=2)
