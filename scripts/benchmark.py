"""Time one Marin preset on synthetic documents, without staging data or saving weights."""

import argparse
import json
import os
import random
import time

import torch
from torch import distributed as dist

from marin_moe.config import GrugMoeConfig
from marin_moe.data import PackedDocumentStream
from marin_moe.distributed import init_distributed
from marin_moe.train import Trainer


def synthetic_stream(config, rank, world):
    # The packer assigns a stream to each global row. Changing the number of
    # ranks or microbatches keeps the documents and attention boundaries fixed.
    rng = random.Random(987)
    lengths = (128, 256, 512, 768, 1024, 1536, 2048)
    documents = [
        rng.choices(range(3, 128000), k=rng.choice(lengths)) for _ in range(1024)
    ]
    return PackedDocumentStream(
        {"synthetic": documents},
        seq_len=config.seq_len,
        seed=42,
        global_bs=config.bs,
        rank=rank,
        world_size=world,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rung", required=True, choices=("r1", "r2", "r3", "r4"))
    parser.add_argument("--micro-batch-size", required=True, type=int)
    parser.add_argument(
        "--steps", type=int, default=20, help="Timed steps after five warmup steps"
    )
    args = parser.parse_args()
    config = GrugMoeConfig.rung(int(args.rung[1]))
    if not 1 <= args.steps <= config.steps - 5:
        parser.error("Timed steps and warmup must fit in the training schedule")
    if not torch.cuda.is_available():
        parser.error("Full presets require CUDA. Use python tiny.py on CPU.")

    device = torch.device("cuda", int(os.environ.get("LOCAL_RANK", 0)))
    torch.cuda.set_device(device)
    torch.manual_seed(42)
    torch.set_float32_matmul_precision("highest")
    rank = int(os.environ.get("RANK", 0))
    world = int(os.environ.get("WORLD_SIZE", 1))
    stream = synthetic_stream(config, rank, world)
    mesh, _ = init_distributed(device, world, rank, cp_size=1)
    trainer = Trainer(
        config, stream, device=device, mesh=mesh, micro_batch_size=args.micro_batch_size
    )
    try:
        for _ in range(5):
            trainer.train_step()
        if world > 1:
            dist.barrier()
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        start = time.perf_counter()
        for _ in range(args.steps):
            report = trainer.train_step()
            torch.cuda.synchronize()
        elapsed = time.perf_counter() - start
        # Report the slowest rank and the largest allocation across all GPUs.
        stats = torch.tensor(
            [elapsed, torch.cuda.max_memory_allocated()],
            device=device,
            dtype=torch.float64,
        )
        if world > 1:
            dist.all_reduce(stats, op=dist.ReduceOp.MAX)
        if rank == 0:
            seconds, peak = stats.tolist()
            print(
                json.dumps(
                    {
                        **vars(args),
                        "gpu": torch.cuda.get_device_name(),
                        "world_size": world,
                        "ms_per_step": seconds * 1000 / args.steps,
                        "tokens_per_second": config.tpb * args.steps / seconds,
                        "peak_allocated_gib": peak / 2**30,
                        "final_loss": report["loss"],
                    }
                )
            )
    finally:
        trainer.close()
        if dist.is_initialized():
            dist.destroy_process_group()


if __name__ == "__main__":
    main()
