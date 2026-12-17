"""Ten CPU steps through a miniature Marin MoE. Run with python tiny.py."""

import torch

from marin_moe.config import GrugMoeConfig
from marin_moe.data import PackedDocumentStream
from marin_moe.model import GrugMoeModel
from marin_moe.optimizer import build_optimizer, set_schedule

torch.set_num_threads(1)
seed = 42
config = GrugMoeConfig.smoke()
model = GrugMoeModel(config, seed=seed)
optimizer = build_optimizer(model, config)

# Each document has four content tokens. The packer adds BOS and EOS.
documents = [[3, 4, 3 + i, 4] for i in range(10)]
stream = PackedDocumentStream(
    {"synthetic": documents}, seq_len=config.seq_len, bos_id=1, eos_id=2, seed=seed
)

for step in range(1, config.steps + 1):
    batch = stream.batch(config.bs)
    targets = batch.target_ids
    set_schedule(optimizer, config, step / config.steps)
    optimizer.zero_grad(set_to_none=True)
    out = model(batch.input_ids, batch.metadata, targets=targets)
    # The packer marks targets that would cross a document boundary with -100.
    loss = out.nll / (targets != -100).sum()
    loss.backward()
    optimizer.step()

    # Balance over all valid inputs, including EOS even when its target is -100.
    for layer, scores in zip(model.layers, out.router_scores, strict=True):
        layer.router.update(scores, batch.metadata.is_valid)
    print(f"step {step:2d}  loss {loss.item():.6f}")
