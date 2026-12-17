"""Changing GPU count must keep benchmark work comparable."""

import torch

from marin_moe.config import GrugMoeConfig
from scripts.benchmark import synthetic_stream


def test_synthetic_workload_is_fixed_across_world_sizes():
    config = GrugMoeConfig.rung(2)
    four = synthetic_stream(config, rank=0, world=4)
    eight = [synthetic_stream(config, rank=i, world=8) for i in range(2)]
    for _ in range(2):
        batch = four.batch(16)
        shards = [stream.batch(8) for stream in eight]
        assert batch.input_ids.shape == (16, 4096)
        assert batch.input_ids.max() < config.vocab_size
        assert torch.equal(batch.input_ids, torch.cat([b.input_ids for b in shards]))
        assert torch.equal(batch.target_ids, torch.cat([b.target_ids for b in shards]))
        assert torch.equal(
            batch.metadata.is_bos, torch.cat([b.metadata.is_bos for b in shards])
        )
