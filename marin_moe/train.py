"""Train fixed-top-k Marin MoE on one continuous learning-rate schedule."""

import argparse
import json
import math
import os
from dataclasses import asdict, replace
from pathlib import Path

import torch
from torch import distributed as dist

from .checkpoint import (
    check_run_directory,
    enable_determinism,
    load_checkpoint,
    prune_step_checkpoints,
    read_checkpoint_runtime,
    save_checkpoint,
)
from .config import GrugMoeConfig, OptimizerConfig
from .data import (
    BatchPrefetch,
    PackedDocumentStream,
    load_manifest,
    load_levanter_tokenizer,
)
from .distributed import CPContext, init_distributed
from .eval import (
    add_eval_arguments,
    check_eval_arguments,
    load_validation,
    report_validation,
)
from .model import GrugMoeModel, build_sharded_model, cast_training_storage
from .norms import local_tensor
from .optimizer import build_optimizer, set_schedule


class Trainer:
    """One optimizer step consumes a global batch and updates each router once."""

    def __init__(
        self,
        config: GrugMoeConfig,
        stream: PackedDocumentStream,
        *,
        device="cpu",
        mesh=None,
        cp_context: CPContext | None = None,
        checkpoint_dir=None,
        run_id=None,
        seed: int = 42,
        save_every=0,
        storage_dtype=None,
        micro_batch_size=None,
        opt_cfg: OptimizerConfig = OptimizerConfig(),
    ):
        self.config, self.stream = config, stream
        self.device = torch.device(device)
        if self.device.type == "cuda":
            if self.device.index is None:
                self.device = torch.device("cuda", torch.cuda.current_device())
            torch.cuda.set_device(self.device)

        self.group = mesh.get_group() if mesh is not None else None
        self.world_size = mesh.size() if mesh is not None else 1
        self.cp_context = cp_context
        # Data parallel ranks split rows. Context parallel ranks split each row.
        cp_size = cp_context.size if cp_context is not None else 1
        dp_size, remainder = divmod(self.world_size, cp_size)
        if remainder or config.seq_len % cp_size or config.bs % dp_size:
            raise ValueError("Global batch and sequence must divide DP/CP geometry")
        self.local_bs = config.bs // dp_size
        self.micro_batch_size = (
            self.local_bs if micro_batch_size is None else micro_batch_size
        )
        if (
            type(self.micro_batch_size) is not int
            or self.micro_batch_size <= 0
            or self.local_bs % self.micro_batch_size
        ):
            raise ValueError(
                "micro_batch_size must be a positive divisor of the local batch size"
            )
        if save_every < 0:
            raise ValueError("save_every must be nonnegative")
        self.save_every = save_every

        if type(seed) is not int:
            raise ValueError("Training requires an integer seed shared across ranks")
        self.seed = seed
        if mesh is not None:
            self.model = build_sharded_model(
                config, mesh, self.device, seed, storage_dtype
            )
        else:
            self.model = GrugMoeModel(config, seed=seed).to(self.device)
            if self.device.type == "cuda" and storage_dtype is None:
                storage_dtype = torch.bfloat16
            if storage_dtype is not None:
                cast_training_storage(self.model, storage_dtype)

        self.opt_cfg = opt_cfg
        self.optimizer = build_optimizer(self.model, config, self.opt_cfg)
        self._resume_config = {
            "config": asdict(config.with_expert_widths()),
            "optimizer": asdict(self.opt_cfg),
            "storage_dtype": str(storage_dtype),
            "device": self.device.type,
            "fsdp": mesh is not None,
            "cp_size": cp_size,
            "micro_batch_size": self.micro_batch_size,
        }
        run_id = run_id or f"d{config.d}_marin_s{seed}"
        if run_id in {".", ".."} or Path(run_id).name != run_id:
            raise ValueError("run_id must be one path component")
        self.checkpoint_dir = (
            Path(checkpoint_dir).expanduser() / run_id
            if checkpoint_dir is not None
            else None
        )
        self._last_checkpoint = None
        self.step = 0
        self.prefetch = None

    @property
    def milestone_step(self):
        return round(0.8 * self.config.steps)

    def close(self):
        if self.prefetch is not None:
            self.prefetch.close()
            self.prefetch = None

    def _sum(self, value):
        if self.group is not None:
            dist.all_reduce(value, group=self.group)
        return value

    def _next_batch(self):
        if self.device.type != "cuda":
            return self.stream.batch(self.local_bs).to(self.device)
        if self.prefetch is None:
            self.prefetch = BatchPrefetch(
                self.stream, self.local_bs, pin=True, device=self.device
            )
        return self.prefetch.next().to(self.device, non_blocking=True)

    def train_step(self):
        if self.step >= self.config.steps:
            raise ValueError("Training schedule is finished")

        batch = self._next_batch()
        inputs, metadata = batch.input_ids, batch.metadata
        targets = batch.target_ids.masked_fill(~metadata.is_valid, -100)
        cp = self.cp_context
        if cp is not None:
            lo, hi = cp.bounds(targets.shape[-1])
            inputs, targets = inputs[:, lo:hi], targets[:, lo:hi]
            metadata = metadata[:, lo:hi]

        # Every microbatch divides by the same global count, even when rows
        # contain different numbers of document boundaries.
        count = self._sum((targets != -100).sum())
        if not count:
            raise ValueError("No scored tokens in the global batch")
        self.model.train()
        self.optimizer.zero_grad(set_to_none=True)

        scores_by_layer = [[] for _ in self.model.layers]
        nll_total = torch.zeros((), device=self.device)
        micro_bs = self.micro_batch_size
        defer_sync = self.group is not None and micro_bs < self.local_bs
        try:
            for start in range(0, self.local_bs, micro_bs):
                row = slice(start, start + micro_bs)
                if defer_sync:
                    self.model.set_requires_gradient_sync(row.stop == self.local_bs)
                out = self.model(
                    inputs[row],
                    metadata[row],
                    targets=targets[row],
                    cp_context=cp,
                    global_metadata=batch.metadata[row] if cp is not None else None,
                )
                # FSDP averages gradients across ranks. Undo that average.
                (self.world_size * (out.nll / count)).backward()
                nll_total += out.nll.detach()
                for chunks, scores in zip(
                    scores_by_layer, out.router_scores, strict=True
                ):
                    chunks.append(scores)
        finally:
            if defer_sync:
                self.model.set_requires_gradient_sync(True)

        # A bad backward pass can leave the loss finite. Fold the local check
        # into the loss reduction so all ranks stop before either update.
        grads = [
            local_tensor(p.grad) for p in self.model.parameters() if p.grad is not None
        ]
        # A masked router score can still corrupt the next batch's bias.
        scores = [s for chunks in scores_by_layer for s in chunks]
        largest = torch.nn.utils.get_total_norm(
            [t for t in grads + scores if t.numel()], math.inf
        )
        nll_total.masked_fill_(~torch.isfinite(largest), math.nan)
        loss = float(self._sum(nll_total) / count)
        if not math.isfinite(loss):
            raise FloatingPointError(
                f"Non-finite loss, gradient or router score at step {self.step + 1}"
            )

        progress = (self.step + 1) / self.config.steps
        lr_multiplier = set_schedule(
            self.optimizer, self.config, progress, self.opt_cfg
        )
        self.optimizer.step()
        # Update the next batch's routing bias from all rows, including EOS.
        for layer, chunks in zip(self.model.layers, scores_by_layer, strict=True):
            layer_scores = chunks[0] if len(chunks) == 1 else torch.cat(chunks)
            layer.router.update(
                layer_scores, metadata.is_valid, process_group=self.group
            )

        self.step += 1
        return {
            "step": self.step,
            "loss": loss,
            "scored_tokens_step": int(count),
            "lr_multiplier": lr_multiplier,
        }

    def save(self, path):
        self.close()  # Rewind any prefetched batch to the consumed cursor.
        saved = save_checkpoint(
            path,
            self.model,
            self.optimizer,
            self.stream,
            step=self.step,
            extra={
                **self._resume_config,
                "seed": self.seed,
                "deterministic": torch.are_deterministic_algorithms_enabled(),
            },
            device=self.device,
            group=self.group,
        )
        if self.checkpoint_dir and saved.parent == self.checkpoint_dir.resolve():
            self._last_checkpoint = saved
        return saved

    def resume(self, path):
        self.close()
        runtime = read_checkpoint_runtime(path, group=self.group)
        extra = runtime["extra"]
        for key, value in self._resume_config.items():
            if extra.get(key) != value:
                raise ValueError(
                    f"Checkpoint configuration mismatch for {key}: saved {extra.get(key)}, requested {value}"
                )
        if (
            "deterministic" in extra
            and extra["deterministic"] != torch.are_deterministic_algorithms_enabled()
        ):
            raise ValueError("Resume with the original --deterministic setting")
        if self.seed != extra["seed"]:
            raise ValueError("Checkpoint initialization seed mismatch")
        if not 0 <= runtime["step"] <= self.config.steps:
            raise ValueError("Checkpoint step is outside the training schedule")
        load_checkpoint(
            path,
            self.model,
            self.optimizer,
            self.stream,
            runtime=runtime,
            device=self.device,
            group=self.group,
        )
        self.step = runtime["step"]
        self._last_checkpoint = Path(path).expanduser().resolve()

    def run(self, until=None):
        """Yield step metrics and checkpoint before yielding each saved step."""
        until = self.config.steps if until is None else until
        if not self.step <= until <= self.config.steps:
            raise ValueError("Until must be in the remaining continuous schedule")
        try:
            if self.checkpoint_dir is not None and self.step < until:
                check_run_directory(
                    self.checkpoint_dir,
                    self._last_checkpoint,
                    self.milestone_step,
                    group=self.group,
                )
            while self.step < until:
                report = self.train_step()
                periodic = self.save_every and self.step % self.save_every == 0
                if self.checkpoint_dir is not None and (
                    periodic or self.step in (self.milestone_step, until)
                ):
                    name = (
                        "branch_80"
                        if self.step == self.milestone_step
                        else f"step_{self.step}"
                    )
                    self.save(self.checkpoint_dir / name)
                    if name != "branch_80":
                        prune_step_checkpoints(self.checkpoint_dir, group=self.group)
                yield report
        finally:
            self.close()


def _pretrain(args, *, device, rank, world):
    torch.manual_seed(args.seed)
    torch.set_float32_matmul_precision("highest")
    if args.smoke:
        config = GrugMoeConfig.smoke(bs=world, backend=args.backend)
        run_id = f"smoke_s{args.seed}"
        sources = {"synthetic": [[3, 4, 3 + i % 20, 4] for i in range(world * 10)]}
        weights = None
        bos, eos = 1, 2
    else:
        config = replace(GrugMoeConfig.rung(int(args.rung[-1])), backend=args.backend)
        run_id = f"{args.rung}_marin_s{args.seed}"
        bos, eos = 128000, 128001
        sources, weights = load_manifest(args.manifest)
    tokenizer = None
    if args.levanter_train_tokenizer:
        tokenizer = load_levanter_tokenizer(args.levanter_train_tokenizer)
        run_id += "_levanter"
    elif args.levanter_targets:
        run_id += "_levanter_targets"
    validation = load_validation(args, config, train_sources=sources)

    # Ranks that split a sequence read the same rows before slicing them in train_step.
    stream = PackedDocumentStream(
        sources,
        weights,
        seq_len=config.seq_len,
        bos_id=bos,
        eos_id=eos,
        rank=rank // args.cp,
        world_size=world // args.cp,
        seed=args.seed,
        stream_tag="branch_a",  # Part of the original document shuffle seed.
        global_bs=config.bs,
        levanter_targets=args.levanter_targets,
        levanter_tokenizer=tokenizer,
    )
    mesh, cp = init_distributed(device, world, rank, args.cp)
    trainer = Trainer(
        config,
        stream,
        device=device,
        mesh=mesh,
        cp_context=cp,
        checkpoint_dir=args.checkpoint_dir or (None if args.smoke else "checkpoints"),
        run_id=args.run_id or run_id,
        seed=args.seed,
        save_every=args.save_every,
        micro_batch_size=args.micro_batch_size,
    )
    if args.resume:
        trainer.resume(args.resume)
    for report in trainer.run(args.until):
        if rank == 0:
            print(json.dumps(report), flush=True)

    report_validation(
        trainer.model, validation, bos_id=bos, eos_id=eos, group=trainer.group
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    recipe = parser.add_mutually_exclusive_group()
    recipe.add_argument(
        "--rung",
        choices=["r1", "r2", "r3", "r4"],
        default="r1",
        help="Model size (default: r1)",
    )
    recipe.add_argument(
        "--smoke", action="store_true", help="Train a tiny synthetic model"
    )
    parser.add_argument("--backend", choices=["auto", "reference"], default="auto")
    parser.add_argument("--manifest", help="Training mixture manifest")
    objective = parser.add_mutually_exclusive_group()
    objective.add_argument(
        "--levanter-targets",
        action="store_true",
        help="Score all next-token pairs within each row, keeping the same training inputs",
    )
    objective.add_argument(
        "--levanter-train-tokenizer",
        metavar="TOKENIZER_JSON",
        help="Retokenize complete training documents with Marin's space before EOS and score all pairs within rows",
    )
    add_eval_arguments(parser)
    parser.add_argument(
        "--checkpoint-dir", help="Defaults to ./checkpoints for full runs"
    )
    parser.add_argument("--resume", help="Path to a completed checkpoint directory")
    parser.add_argument("--run-id")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--save-every", type=int, default=500)
    parser.add_argument(
        "--micro-batch-size", type=int, help="Rows per forward pass on each rank"
    )
    parser.add_argument("--until", type=int, help="Stop after this optimizer step")
    parser.add_argument(
        "--cp",
        type=int,
        choices=[1, 2, 4],
        default=1,
        help="Ranks per sequence (default: 1)",
    )
    args = parser.parse_args()
    if args.smoke and not torch.cuda.is_available():
        # Thread pool overhead dominates the tiny matrix multiplies.
        torch.set_num_threads(1)
    if args.smoke and args.levanter_train_tokenizer:
        parser.error("--levanter-train-tokenizer requires a staged training manifest")
    if args.smoke and args.manifest:
        parser.error("--smoke uses a synthetic mixture")
    if not args.smoke and not args.manifest:
        parser.error("--manifest is required for full training")
    check_eval_arguments(parser, args)

    world, rank = (
        int(os.environ.get("WORLD_SIZE", "1")),
        int(os.environ.get("RANK", "0")),
    )
    device = (
        torch.device("cuda", int(os.environ.get("LOCAL_RANK", "0")))
        if torch.cuda.is_available()
        else torch.device("cpu")
    )
    if device.type != "cuda" and not args.smoke:
        parser.error("Full training requires CUDA. Use --smoke for a small CPU run.")
    if world % args.cp:
        parser.error("--cp must divide WORLD_SIZE")
    if args.cp > 1 and args.backend == "reference":
        parser.error("Context parallelism requires a fast attention backend")
    if device.type == "cuda":
        torch.cuda.set_device(device)
    mode = torch.get_deterministic_debug_mode()
    try:
        if args.deterministic:
            enable_determinism()
        _pretrain(args, device=device, rank=rank, world=world)
    finally:
        torch.set_deterministic_debug_mode(mode)
        if dist.is_initialized():
            dist.destroy_process_group()


if __name__ == "__main__":
    main()
