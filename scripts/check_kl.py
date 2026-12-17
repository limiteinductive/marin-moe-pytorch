"""Compare actual training logits with next-token predictions on growing prefixes."""

import argparse
import json
import random
from contextlib import ExitStack

import torch
from torch.nn import functional as F
from torch.overrides import TorchFunctionMode

from marin_moe.checkpoint import enable_determinism, open_checkpoint
from marin_moe.config import GrugMoeConfig
from marin_moe.model import GrugMoeModel
from marin_moe.packing import TokenMetadata


class _TrainingLogits(TorchFunctionMode):
    """Observe the logits going into CE, including the chunked training path."""

    def __init__(self):
        self.chunks = []

    def __torch_function__(self, func, types, args=(), kwargs=None):
        if func is F.cross_entropy:
            self.chunks.append(args[0].detach())
        return func(*args, **(kwargs or {}))


@torch.no_grad()
def check_prefixes(model, documents, *, lengths=None):
    """Pack complete documents for training, then predict without seeing future tokens."""
    device = next(model.parameters()).device
    if not documents or any(len(doc) < 2 for doc in documents):
        raise ValueError("Provide nonempty documents including BOS and EOS")
    positions = []
    offset = 0
    for doc in documents:
        for end in range(1, len(doc)):
            if lengths is None or end in lengths or end == len(doc) - 1:
                positions.append((offset, end))
        offset += len(doc)
    ids = torch.tensor([token for doc in documents for token in doc], device=device)
    bounds = torch.tensor([0, *map(len, documents)], device=device).cumsum(0)
    metadata = TokenMetadata.from_cu_seqlens(bounds, len(ids), True)
    targets = ids.roll(-1).masked_fill(metadata.is_eos, -100)
    routes = []

    def record_route(module, args, result):
        routes.append(result.dispatch_ids[0])

    with ExitStack() as stack:
        stack.callback(model.train, model.training)
        for layer in model.layers:
            handle = layer.router.register_forward_hook(record_route)
            stack.callback(handle.remove)

        model.train()
        with _TrainingLogits() as capture:
            model(ids[None], metadata, targets=targets[None])
        rows = [start + end - 1 for start, end in positions]
        train = torch.cat(capture.chunks)[rows]
        train_routes = torch.stack(routes, dim=1)[rows]
        del capture

        model.eval()
        predictions, choices = [], []
        for start, end in positions:
            # The caller has not yet seen EOS or even the final length.
            prefix = TokenMetadata.from_cu_seqlens(
                torch.tensor([0, end], device=device), end, False
            )
            routes.clear()
            logits = model(ids[None, start : start + end], prefix)
            predictions.append(logits[0, -1].clone())
            del logits
            choices.append(torch.stack([r[-1] for r in routes]))

    # Reference FSDP returns BF16 logits. Cross-entropy receives their
    # lossless FP32 expansion, so compare predictions in that same dtype.
    infer = torch.stack(predictions).to(train.dtype)
    if not torch.isfinite(train).all() or not torch.isfinite(infer).all():
        raise ValueError("Non-finite logits")
    logp = train.double().log_softmax(-1)
    logq = infer.double().log_softmax(-1)
    # Sum p log(p/q) + q - p. The extra terms sum to zero. Near equality
    # expm1 avoids cancellation that can hide a tiny positive KL.
    delta = logq - logp
    p = logp.exp()
    kl = torch.where(
        delta.abs() < 0.5, p * (delta.expm1() - delta), logq.exp() - p - p * delta
    ).sum(-1)
    changed = (
        train.contiguous().view(torch.uint8) != infer.contiguous().view(torch.uint8)
    ).any(-1)
    return {
        "predictions": len(train),
        "mean_kl_nats": kl.mean().item(),
        "max_kl_nats": kl.max().item(),
        "max_logit_error": (train - infer).abs().max().item(),
        "different_logits_rows": changed.sum().item(),
        "different_top1": (train.argmax(-1) != infer.argmax(-1)).sum().item(),
        "different_routes": (train_routes != torch.stack(choices)).any(-1).sum().item(),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--checkpoint", help="Use this snapshot instead of a tiny CPU model"
    )
    parser.add_argument(
        "--strict",
        action="store_true",
        help="Fail on any logit byte or expert ID change",
    )
    parser.add_argument(
        "--deterministic",
        action="store_true",
        help="Also enable deterministic kernels for older or ordinary checkpoints",
    )
    parser.add_argument(
        "--full-window",
        action="store_true",
        help="Sample 70 prefixes across a packed 4,096-token row",
    )
    args = parser.parse_args()
    if args.full_window and not args.checkpoint:
        parser.error("--full-window requires a full-size checkpoint")
    with ExitStack() as stack:
        if args.checkpoint:
            model, runtime, _ = stack.enter_context(
                open_checkpoint(args.checkpoint, deterministic=args.deterministic)
            )
            _, bos, eos, _ = runtime["data"]["geometry"]
            rank = runtime["rank"]
        else:
            if args.deterministic:
                enable_determinism()
            model = GrugMoeModel(GrugMoeConfig.smoke(backend="reference"), seed=42)
            rank, bos, eos = 0, 1, 2
        if args.full_window:
            if model.config.seq_len != 4096 or model.config.vocab_size != 128256:
                parser.error("--full-window requires a Marin preset")
            docs = [
                [bos, *random.Random(i).choices(range(3, 128000), k=size - 2), eos]
                for i, size in enumerate((371, 3087, 638))
            ]
            # Probe kernel tile boundaries, the local window and each last prediction.
            lengths = {
                1,
                2,
                7,
                16,
                17,
                31,
                32,
                64,
                65,
                160,
                319,
                320,
                1024,
                1025,
                2050,
                3072,
            }
            for boundary in (128, 256, 512, 2048):
                lengths.update([boundary - 1, boundary, boundary + 1])
            result = check_prefixes(model, docs, lengths=lengths)
        else:
            result = check_prefixes(model, [[bos, 3, 5, eos], [bos, 8, 6, 3, 7, eos]])
        if rank == 0:
            print(
                json.dumps(
                    {
                        "deterministic": torch.are_deterministic_algorithms_enabled(),
                        **result,
                    }
                )
            )
        if args.strict and (
            result["different_logits_rows"] or result["different_routes"]
        ):
            raise SystemExit("Training and prefix inference differ")


if __name__ == "__main__":
    main()
