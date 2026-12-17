"""Exercise grouped MoE and FlashAttention 3 together on a Hopper GPU."""

import os
from contextlib import ExitStack, closing

import pytest
import torch

from marin_moe.config import GrugMoeConfig, RouterConfig
from marin_moe.data import PackedDocumentStream
from marin_moe.kernels.attention import _load_fa3
from marin_moe.train import Trainer
from scripts.check_kl import check_prefixes

from .bitwise import assert_bitwise, assert_training_state


@pytest.mark.skipif(not torch.cuda.is_available(), reason="Requires CUDA")
def test_hopper_deterministic_resume(tmp_path):
    if torch.cuda.get_device_capability()[0] != 9 or not hasattr(torch, "_grouped_mm"):
        pytest.skip("Requires Hopper and grouped matrix multiplies")
    if os.getenv("CUBLAS_WORKSPACE_CONFIG") not in (":4096:8", ":16:8"):
        pytest.skip("Set CUBLAS_WORKSPACE_CONFIG=:4096:8 before starting Python")
    if not hasattr(_load_fa3(), "flash_attn_varlen_func"):
        pytest.skip("Requires FlashAttention 3")

    config = GrugMoeConfig(
        d=256, L=2, n_heads=2, vocab_size=512, bs=1, router=RouterConfig(N=8)
    )

    def trainer():
        stream = PackedDocumentStream(
            {"docs": [list(range(3, 512)) * 5, [5, 6, 7] * 512]},
            seq_len=config.seq_len,
            bos_id=1,
            eos_id=2,
            seed=42,
        )
        return Trainer(config, stream, device="cuda", seed=42)

    mode = torch.get_deterministic_debug_mode()
    torch.use_deterministic_algorithms(True)
    with ExitStack() as stack:
        stack.callback(torch.set_deterministic_debug_mode, mode)
        original = stack.enter_context(closing(trainer()))
        original.train_step()
        original.save(tmp_path / "step_1")
        resumed = stack.enter_context(closing(trainer()))
        resumed.resume(tmp_path / "step_1")
        assert_bitwise(resumed.model.state_dict(), original.model.state_dict())
        assert_bitwise(resumed.optimizer.state_dict(), original.optimizer.state_dict())
        assert_bitwise(resumed.train_step(), original.train_step())
        assert_training_state(resumed.model, resumed.optimizer, original)

        # Score the same tokens in a packed row and without any future context.
        docs = [[1, 5, 7, 2], [1, *range(3, 135), 2]]
        report = check_prefixes(resumed.model, docs, lengths={1, 3, 127, 128, 129})
        assert report.pop("predictions") == 8
        assert all(value == 0 for value in report.values())
