"""Document-masked held-out nats per token."""

import argparse
import json
import math

import torch
from torch import distributed as dist

from .checkpoint import open_checkpoint
from .data import (
    LLAMA_SPACE_MERGES,
    VOCAB_SIZE,
    evaluation_batches,
    levanter_eval_batches,
    load_eval_manifest,
    load_levanter_manifest,
    marin_eval_batches,
)


@torch.no_grad()
def evaluate(
    model, domains, *, device="cpu", process_group=None, marin_eval_compat=False
):
    """Score finite per-domain batches and average the domain means."""
    was_training = model.training
    model.eval()
    reports = {}
    try:
        for name, batches in domains.items():
            loss = 0.0
            count = scored = 0
            for batch in batches:
                batch = batch.to(device)
                targets = batch.target_ids.masked_fill(~batch.metadata.is_valid, -100)
                out = model(batch.input_ids, batch.metadata, targets=targets)
                loss += float(out.nll)
                del out
                batch_scored = int((targets != -100).sum())
                scored += batch_scored
                denom = batch.levanter_equiv_tokens
                if marin_eval_compat:
                    if denom is None or denom < batch_scored:
                        raise ValueError(
                            "Missing or invalid Levanter-equivalent denominator"
                        )
                    count += denom
                else:
                    if denom is not None:
                        raise ValueError("Marin compatibility batches require opt-in")
                    count += batch_scored

            total = torch.tensor(loss, device=device, dtype=torch.float32)
            tokens = torch.tensor([count, scored], device=device, dtype=torch.int64)
            if process_group is not None:
                torch.distributed.all_reduce(total, group=process_group)
                torch.distributed.all_reduce(tokens, group=process_group)
            count, scored = tokens.tolist()
            if not scored:
                raise ValueError(f"No scored tokens in {name}")
            mean = float(total / count)
            if not math.isfinite(mean):
                raise FloatingPointError(f"Non-finite evaluation loss in {name}")
            report = {"nats_per_token": mean, "tokens": count}
            if marin_eval_compat:
                report.update(scored_tokens=scored, levanter_equiv_tokens=count)
            reports[name] = report
    finally:
        model.train(was_training)
    if not reports:
        raise ValueError("No held-out domains")
    return {
        "macro": sum(report["nats_per_token"] for report in reports.values())
        / len(reports),
        "domains": reports,
    }


def evaluate_suites(
    model,
    suites,
    *,
    seq_len,
    batch_size,
    bos_id,
    eos_id,
    pad_id=0,
    rank=0,
    world_size=1,
    device="cpu",
    process_group=None,
    marin_eval_compat=False,
    trailing_ws_token_ids=None,
    levanter_suites=None,
):
    """Score native, historical and Levanter inputs under separate names."""
    batch_kwargs = dict(
        seq_len=seq_len,
        batch_size=batch_size,
        bos_id=bos_id,
        eos_id=eos_id,
        pad_id=pad_id,
        rank=rank,
        world_size=world_size,
    )
    passes = [(suites, evaluation_batches, "")]
    if marin_eval_compat:
        passes.append((suites, marin_eval_batches, "_marin_compat"))
    if levanter_suites:
        passes.append((levanter_suites, levanter_eval_batches, "_levanter"))

    for sources, batch_fn, suffix in passes:
        kwargs = batch_kwargs.copy()
        if batch_fn is marin_eval_batches:
            if trailing_ws_token_ids is None:
                trailing_ws_token_ids = (
                    LLAMA_SPACE_MERGES
                    if model.config.vocab_size == VOCAB_SIZE
                    else frozenset()
                )
            kwargs["trailing_ws_token_ids"] = trailing_ws_token_ids
        for suite, domains in sources.items():
            batches = {
                name: batch_fn(source, **kwargs) for name, source in domains.items()
            }
            result = evaluate(
                model,
                batches,
                device=device,
                process_group=process_group,
                marin_eval_compat=batch_fn is marin_eval_batches,
            )
            if batch_fn is levanter_eval_batches:
                # Levanter averages its per-domain scores in FP32.
                means = [r["nats_per_token"] for r in result["domains"].values()]
                result["macro"] = torch.tensor(means, dtype=torch.float32).mean().item()
            yield suite + suffix, result


def add_eval_arguments(parser):
    parser.add_argument(
        "--deterministic",
        action="store_true",
        help="Use deterministic PyTorch and FlashAttention kernels",
    )
    parser.add_argument("--eval-manifest", help="Content-only evaluation data")
    parser.add_argument("--eval-local-batch", type=int, default=8)
    parser.add_argument(
        "--marin-eval-compat",
        action="store_true",
        help="Also report the historical approximate denominator",
    )
    parser.add_argument(
        "--levanter-eval-manifest",
        help="Separately tokenized evaluation data with document boundaries",
    )


def check_eval_arguments(parser, args):
    if args.marin_eval_compat and not args.eval_manifest:
        parser.error("--marin-eval-compat requires --eval-manifest")
    if args.eval_local_batch <= 0:
        parser.error("--eval-local-batch must be positive")


def load_validation(args, config, *, train_sources=None):
    """Validate manifests before the first training step."""
    suites = (
        load_eval_manifest(args.eval_manifest, train_sources=train_sources)
        if args.eval_manifest
        else {}
    )
    levanter = (
        load_levanter_manifest(args.levanter_eval_manifest, train_sources=train_sources)
        if args.levanter_eval_manifest
        else {}
    )
    if config.vocab_size != VOCAB_SIZE and any(
        source.identity[0].endswith(".bin")
        for suite in (suites, levanter)
        for domains in suite.values()
        for source in domains.values()
    ):
        raise ValueError("Staged Marin evaluation requires the Llama-3 vocabulary")
    return dict(
        suites=suites,
        levanter_suites=levanter,
        batch_size=args.eval_local_batch,
        marin_eval_compat=args.marin_eval_compat,
    )


def report_validation(model, validation, *, bos_id, eos_id, pad_id=0, group=None):
    rank = dist.get_rank(group) if group is not None else 0
    world = dist.get_world_size(group) if group is not None else 1
    for suite, result in evaluate_suites(
        model,
        **validation,
        seq_len=model.config.seq_len,
        bos_id=bos_id,
        eos_id=eos_id,
        pad_id=pad_id,
        rank=rank,
        world_size=world,
        device=next(model.parameters()).device,
        process_group=group,
    ):
        if rank == 0:
            print(json.dumps({"validation": suite, **result}), flush=True)


def main():
    parser = argparse.ArgumentParser(
        description="Score a checkpoint without resuming training."
    )
    parser.add_argument(
        "--checkpoint", required=True, help="Completed checkpoint directory"
    )
    add_eval_arguments(parser)
    args = parser.parse_args()
    check_eval_arguments(parser, args)
    if not (args.eval_manifest or args.levanter_eval_manifest):
        parser.error("Provide --eval-manifest or --levanter-eval-manifest")

    with open_checkpoint(args.checkpoint, deterministic=args.deterministic) as (
        model,
        runtime,
        group,
    ):
        data = runtime["data"]
        _, bos, eos, pad = data["geometry"]
        validation = load_validation(args, model.config)
        # Compare paths from checkpoint metadata without opening the training files.
        train_paths = {info[0] for info, _ in data["sources"].values() if info}
        for key in ("suites", "levanter_suites"):
            for domains in validation[key].values():
                if any(
                    source.identity[0] in train_paths for source in domains.values()
                ):
                    raise ValueError("Train/eval source identity overlap")
        report_validation(
            model,
            validation,
            bos_id=bos,
            eos_id=eos,
            pad_id=pad,
            group=group,
        )


if __name__ == "__main__":
    main()
