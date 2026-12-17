"""Train a small byte-level Marin MoE on eleven stories and score the twelfth."""

import argparse
import hashlib
import json
from pathlib import Path

import torch

from marin_moe.checkpoint import enable_determinism, open_checkpoint
from marin_moe.config import GrugMoeConfig, RouterConfig
from marin_moe.data import PackedDocumentStream, evaluation_batches
from marin_moe.eval import evaluate
from marin_moe.train import Trainer

BOOK = (
    "https://raw.githubusercontent.com/GITenberg/The-Adventures-of-Sherlock-Holmes_1661/"
    "7e5dd2703fbf503c004063e96ab7c61262375e5f/1661.txt"
)
SHA256 = "2a0ce5568625a304f54fbb6bfdeeadf527a1437254b5f0e06b5a9e233d4784a2"

# Each byte is already a token. Reserve three more IDs for the packer.
BOUNDARIES = dict(bos_id=256, eos_id=257, pad_id=258)
CONFIG = GrugMoeConfig(
    d=256,
    L=4,
    n_heads=2,
    n_kv_heads=1,
    vocab_size=259,
    seq_len=512,
    sliding_window=256,
    bs=8,
    steps=100,
    router=RouterConfig(N=32, k_bar=4),
)


def stories(path):
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.hub.download_url_to_file(BOOK, str(path), hash_prefix=SHA256)
    book = path.read_bytes()
    if hashlib.sha256(book).hexdigest() != SHA256:
        raise ValueError(f"Unexpected book contents. Remove {path} to download again.")

    # Skip the contents page and license. Split before packing or shuffling.
    book = book.replace(b"\r\n", b"\n")
    first = book.index(b"\nADVENTURE I. ")
    last = book.index(b"\nXII. THE ADVENTURE OF THE COPPER BEECHES")
    end = book.index(b"\nEnd of the Project Gutenberg")

    def paragraphs(text):
        return [p.strip() for p in text.split(b"\n\n") if p.strip()]

    held_out = paragraphs(book[last:end])
    # Short lines of dialogue can occur in several stories.
    exclude = set(held_out)
    train = [p for p in paragraphs(book[first:last]) if p not in exclude]
    return train, held_out


def score(model, held_out, step):
    batches = evaluation_batches(
        held_out, seq_len=model.config.seq_len, batch_size=model.config.bs, **BOUNDARIES
    )
    result = evaluate(
        model, {"copper_beeches": batches}, device=next(model.parameters()).device
    )
    metrics = result["domains"]["copper_beeches"]
    print(
        json.dumps({"validation": "copper_beeches", "step": step, **metrics}),
        flush=True,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint-dir", type=Path, default=Path("checkpoints"))
    parser.add_argument("--until", type=int, help="Stop after this step and save")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--resume", type=Path, help="Continue a saved Holmes run")
    mode.add_argument("--eval", type=Path, help="Only score this Holmes checkpoint")
    args = parser.parse_args()
    if args.eval and args.until is not None:
        parser.error("--until applies only to training")

    device = "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cpu":
        torch.set_num_threads(1)
    paragraphs, held_out = stories(Path("marin-data/1661.txt"))
    if args.eval:
        with open_checkpoint(args.eval) as (model, runtime, _):
            if runtime["data"]["stream_tag"] != "holmes":
                parser.error("Expected a Holmes checkpoint")
            score(model, held_out, runtime["step"])
        return

    enable_determinism()
    stream = PackedDocumentStream(
        {"holmes": paragraphs},
        seq_len=CONFIG.seq_len,
        global_bs=CONFIG.bs,
        seed=42,
        stream_tag="holmes",
        **BOUNDARIES,
    )
    trainer = Trainer(
        CONFIG,
        stream,
        seed=42,
        device=device,
        checkpoint_dir=args.checkpoint_dir,
        run_id="holmes",
    )
    if args.resume:
        trainer.resume(args.resume)
    else:
        score(trainer.model, held_out, 0)
    for report in trainer.run(args.until):
        print(json.dumps(report), flush=True)
    score(trainer.model, held_out, trainer.step)


if __name__ == "__main__":
    main()
