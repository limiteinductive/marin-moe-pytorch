# Marin MoE in PyTorch

This is a PyTorch baseline for pretraining ablations on [Marin’s May MoE recipe](https://github.com/marin-community/marin/blob/923b10e70ca5af3f41ca88112f6de14d50753302/experiments/grug/moe/README.md#may-recipe-drop-1e18-fit-issue-6074--current-baseline). The [four-seed R1 release](https://github.com/limiteinductive/marin-moe-pytorch/releases/tag/r1-seeds-e71ac41) has loss at every step. Native Paloma loss averaged **3.6054 ± 0.0045** nats per token across seeds 42–45 (sample SD). Both initialization and data order varied.

For an ablation, run the control and variant with the same seeds, staged data, batch geometry and evaluation inputs. Report the difference for each seed and the mean and sample SD of those differences. [Choose a training objective](DATA.md#training-objectives) before you start. The default keeps the objective used in the four-seed release.

## Comparing with Marin

Marin scores the transition from the end of one document (EOS) to the start of the next (BOS). The default PyTorch run skips it. On reconstructed Levanter evaluation inputs, the four R1 checkpoints averaged **3.6991 ± 0.0065** on Paloma. [Marin’s single published R1 run](https://wandb.ai/marin-community/marin_moe/runs/moe_may_compute_opt_d512_ep1) scored **3.5422**.

I retrained R1 from scratch with seed 43 using `--levanter-train-tokenizer` to match Marin’s document encoding and training targets. Levanter Paloma loss fell from **3.7020 to 3.5583** for that seed. [Predictions at document boundaries](DATA.md#r1-boundary-experiment) accounted for 98.5% of the drop. The four-seed SD above applies only to the original objective.

### Original seed 42 runs

The historical approximation below counted some spaces and document transitions at zero loss. Its small gaps to Marin overstate the agreement. On the same width-768 checkpoint, changing how I packed and scored documents moved the result by **0.0483** nats per token.

| Width | Tokens | GPUs | Marin | PyTorch, historical Marin-style eval | PyTorch, native eval |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 512 | 1.44B | 2 × H200 | [3.5422](https://wandb.ai/marin-community/marin_moe/runs/moe_may_compute_opt_d512_ep1) | 3.5532 | 3.6048 |
| 768 | 4.42B | 4 × H200 | [3.2273](https://wandb.ai/marin-community/marin_moe/runs/moe_may_compute_opt_d768_ep1) | 3.2310 | 3.2792 |

The PyTorch scores and training traces come from my original research code. I extracted this trainer afterward and ran short H200 profiles at all four sizes. The four fresh R1 runs used the initial public commit. The original R2 trace still comes from the earlier trainer.

Each score is the mean loss across 16 Paloma domains. Lower is better. The two PyTorch columns score the same checkpoint at each width. [results.json](results.json) has all the domain losses, including the seven Uncheatable domains, for the original seed 42 runs.

The original runs predicted EOS and skipped EOS to BOS. Native evaluation does the same. The historical Marin-style evaluator repacks documents into full windows and approximates Levanter’s denominator. Both evaluators prevent attention across documents. Repacking changes where context resets and which targets count. Most of the shift comes from two domains, TwitterAAE and Gab. The Levanter rescore above uses the four fresh R1 checkpoints.

## Run ten steps on a laptop

Start with Python 3.12 in a fresh checkout. The recipe requires PyTorch 2.15 or newer for per-parameter precision in FSDP2. Older PyTorch versions can also initialize different weights from the same seed.

```sh
python -m venv .venv
source .venv/bin/activate
python -m pip install -e .
python tiny.py
```

[tiny.py](tiny.py) trains one layer on synthetic documents. Each token uses two of eight routed experts. On CPU with PyTorch 2.15 and seed 42, the loss goes from 3.583 to 2.887. Run `python -m marin_moe.train --smoke` on the same CPU to see the full trainer process the same batches. [A test](tests/test_train_cli.py) compares the two loss traces step by step.

### Follow one training step

Start with the loop in [tiny.py](tiny.py). There are two updates at the end of each step.

1. `optimizer.step()` updates the weights using gradients. The [optimizer](marin_moe/optimizer.py) uses MuonH for most hidden matrices, AdamH for the output projection and Adam for embeddings, router projections, attention gates and vectors. The H in MuonH and AdamH means the update preserves each matrix’s Frobenius norm.
2. `layer.router.update(...)` adjusts each expert’s bias for the next batch. The [router](marin_moe/router.py) adds a quantile bias (QB) when choosing two experts, then uses the original scores to mix their outputs.

The subtle part is what counts as a batch. In [this test](tests/test_train.py), two rows each contain 12 tokens. The first packs three documents and the second holds one. We skip predictions across document boundaries, leaving 9 targets in the first row and 11 in the second. Even if we run the rows separately, [Trainer.train_step](marin_moe/train.py) divides both loss sums by 20. The router sees all 24 input tokens and updates its bias once.

One difference from [Marin’s Grug MoE implementation](https://github.com/marin-community/marin/blob/dc25e9ae2f43b747e229c987c8e004664cbce9db/experiments/grug/moe/model.py#L408-L451) matters for routing experiments. Marin averages per-device cutoffs. This trainer pools the batch first. Each token has a cutoff, the highest biased score that missed the top k. Each expert ranks tokens by its raw score minus that cutoff and takes the midpoint around its quota. Distributed runs estimate that midpoint with a [two-pass histogram](marin_moe/distributed.py). The next batch can route differently.

### Change one thing

- **Routing.** Edit [`MarinQBRouter.forward`](marin_moe/router.py) to change which experts see a token, or `update` to change how the next batch is balanced. The [routing test](tests/test_model.py) includes tied scores and a padded token.
- **Attention.** Start at [`fast_attention`](marin_moe/kernels/attention.py). Run `python -m pytest tests/test_attention.py` to compare outputs and gradients against the [token-by-token implementation](marin_moe/attention.py).
- **Schedule.** Pass `opt_cfg=OptimizerConfig(warmup=0.05)` to `Trainer` to try a 5% warmup. Resume checks the saved optimizer settings.
- **Training.** Try a change in [`tiny.py`](tiny.py) first. The [bitwise test](tests/test_train_cli.py) shows where the two loops differ until you carry the change into [`Trainer.train_step`](marin_moe/train.py).

For a different data mixture, follow [holmes.py](scripts/holmes.py). Pass a dictionary of tokenized document collections and your weights to `PackedDocumentStream`, then pass that stream to `Trainer`. The reproduction CLI checks the original nine-source mix. The library also accepts custom data and [named evaluation batches](marin_moe/eval.py).

To follow one token through the experts, set a breakpoint in [`_reference_moe`](marin_moe/model.py) and run `python -m marin_moe.train --smoke --backend reference`.

## Train on one GPU with real text

[holmes.py](scripts/holmes.py) trains on eleven Sherlock Holmes stories and scores *The Adventure of the Copper Beeches* before and after training. Run it from the same checkout with the base install. It downloads [one 595 KB text file from GITenberg](https://github.com/GITenberg/The-Adventures-of-Sherlock-Holmes_1661/blob/7e5dd2703fbf503c004063e96ab7c61262375e5f/1661.txt) to `marin-data/1661.txt` and checks its SHA-256. No account or data staging is needed.

```sh
python scripts/holmes.py
```

This four-layer model routes each token to four of 32 experts. It uses the same packer, optimizer, trainer and checkpoint format as the larger runs. Each byte is a token. Paragraphs are separate documents, and any paragraph that also appears in the held-out story is excluded from training.

On one H200 with PyTorch 2.15 and PyTorch attention, the 100 steps and two evaluations took about 17 seconds. The final score was **1.595 nats per token** over 52,900 targets, including end-of-document tokens. This is a check of the training pipeline. The Marin runs use a different vocabulary and corpus.

To try a restart in a separate directory, run these commands in order. The last command reads the weights and scores the held-out story again.

```sh
python scripts/holmes.py --checkpoint-dir runs/restart --until 25
python scripts/holmes.py --checkpoint-dir runs/restart --resume runs/restart/holmes/step_25
python scripts/holmes.py --eval runs/restart/holmes/step_100
```

The example uses deterministic kernels and falls back to CPU if CUDA is unavailable. Allow about two minutes on a recent laptop. A checkpoint takes about 150 MB. Use a new `--checkpoint-dir` for each independent experiment.

## Marin’s four training presets

The [presets](marin_moe/config.py) cover the full May ladder. Each [transformer block](marin_moe/model.py) runs one shared expert and four of 256 routed experts per token. All four presets use sequences of 4,096 tokens, a 1% warmup and linear decay to zero.

| `--rung` | Width | Layers | Global batch | Steps | Tokens | PyTorch |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| `r1` | 512 | 6 | 32 | 10,980 | 1.44B | [Results](results.json) |
| `r2` | 768 | 8 | 64 | 16,875 | 4.42B | [Results](results.json) |
| `r3` | 1,024 | 11 | 128 | 16,080 | 8.43B | Short GPU profile |
| `r4` | 1,280 | 13 | 256 | 14,325 | 15.02B | Short GPU profile |

The [training log](training-traces.csv) records the loss, scored targets and learning-rate multiplier at every step of both original runs. For a quick comparison, average the loss over steps 901–1,000. I got **4.1164** for R1 and **3.8187** for R2.

I reran the first 1,000 R1 steps with [this trainer](marin_moe/train.py) on one H200 using the same staged data, seed 42 and eight rows per microbatch. The target count and learning-rate multiplier matched at every step. The mean loss over steps 901–1,000 was **4.1161**. The original run used two GPUs, which changes how the router computes its cutoff and how gradients are summed.

For R2 I replayed the first 1,000 batches through the packer and matched every target count. One seed gives no estimate of run-to-run variation. If your counts differ, check document lengths and packing first.

### Check throughput and memory before staging data

[The benchmark](scripts/benchmark.py) trains on synthetic documents using the same model, optimizer and global batch as pretraining. It warms up for five steps, then reports input tokens per second and peak allocated memory per GPU. There are no checkpoint writes or evaluation passes.

```sh
# From the checkout after installing the package on a CUDA machine
python -m pip install kernels
export PYTORCH_ALLOC_CONF=expandable_segments:True OMP_NUM_THREADS=2
torchrun --standalone --nproc-per-node=4 scripts/benchmark.py --rung r2 --micro-batch-size 16 --steps 50
```

The multi-GPU profiles below predate the [fused vocabulary gradient](marin_moe/kernels/norms.py) and [MuonH buffer reuse](marin_moe/optimizer.py). On four H200s, R2 processes 16 rows per rank. Two passes of 8 rows gave 283k tokens/s at 37.7 GiB. One pass of 16 gave **309k tokens/s** at 52.3 GiB. I timed 50 steps each with PyTorch 2.15, CUDA 13.2 and FlashAttention 3. Changing the microbatch size can change rounding. The reproduction commands below keep the original 8 rows per pass.

On eight H200s, R3 fit with 16 rows per pass (89.4 GiB peak per GPU) and R4 fit with 8 (105.3 GiB). I timed only 8 and 6 steps respectively. Leave room for checkpointing and evaluation when planning a full run.

## Reproduce the runs

Use Linux with a CUDA build of PyTorch. Follow [DATA.md](DATA.md) first. Allow roughly 100 GB for staging the shared pool of 15.8B content tokens, plus room for checkpoints. Both Paloma and StarCoderData require accepting their terms on Hugging Face. No data or weights are bundled here.

After staging, choose one of the two runs below. The process counts match the original hardware. Both commands run validation once when training stops, even if you stop early with `--until`. For a training-only trial, omit `--eval-manifest`, `--eval-local-batch` and `--marin-eval-compat`.

```sh
# R1, width 512
torchrun --nproc-per-node=2 -m marin_moe.train --rung r1 --seed 42 \
    --manifest "$MARIN_STAGE/manifest_branch_a.json" --micro-batch-size 8 \
    --eval-manifest "$MARIN_STAGE/eval_manifest.json" --eval-local-batch 16 \
    --marin-eval-compat --save-every 2500

# R2, width 768
torchrun --nproc-per-node=4 -m marin_moe.train --rung r2 --seed 42 \
    --manifest "$MARIN_STAGE/manifest_branch_a.json" --micro-batch-size 8 \
    --eval-manifest "$MARIN_STAGE/eval_manifest.json" --eval-local-batch 16 \
    --marin-eval-compat --save-every 2000
```

For distributed runs, [build_sharded_model](marin_moe/model.py) uses PyTorch FSDP2 to shard each block and then the root module before allocating weights. Each rank initializes its own experts. Dense weights are generated on CPU before each rank copies its slice. The commands split rows across ranks. Optionally, `--cp 2` or `--cp 4` splits each sequence across that many ranks and gathers keys and values for attention. The runs use BF16 compute, FP32 reductions and FP32 Newton–Schulz iterations. On Hopper, the trainer looks for FlashAttention 3 in `flash_attn_interface` first. If you installed Hugging Face `kernels`, it can download FA3 on first use. The FA3 path targets Hopper. Other architectures and runs without FA3 use PyTorch attention with a dense mask, which can require more memory. Reduce the microbatch size to a divisor of the per-rank batch if needed.

### Stop and resume

For repeatable updates, pass `--deterministic` both when starting and when resuming. This enables deterministic PyTorch and FlashAttention kernels and sets the cuBLAS workspace policy if unset. It can cost throughput. Checkpoint evaluation and the [training vs. prefix inference check](DATA.md#check-training-and-prefix-inference) pick up the saved setting automatically.

Add `--until 100` to stop at step 100, then replace that flag with `--resume checkpoints/r1_marin_s42/step_100` for R1. Keep the same data files, rank count and training settings. Resume the latest checkpoint in a run directory. To branch from an older checkpoint, pass its path to `--resume` and choose a fresh `--run-id`. The trainer retains two rolling checkpoints. At exactly 80% it saves `branch_80` in place of `step_N` so you can try another ending from the same weights and optimizer state. Both reported runs continued on the same mixture and schedule through the final 20%.

If the loss, a gradient or a router score on any rank becomes NaN or infinite, all ranks stop before the optimizer and router updates. Resume from the last good checkpoint after investigating the failed step.

To try this on a laptop, run `python -m marin_moe.train --smoke --checkpoint-dir checkpoints --until 4`. Replace `--until 4` with `--resume checkpoints/smoke_s42/step_4` to finish the run.

## Evaluate a checkpoint

Use a completed checkpoint directory. One device can read all shards if it can hold the full model in FP32. For a sharded checkpoint it then applies the BF16 compute policy for scoring. The evaluator needs the staged evaluation files and model checkpoint, with no training data or optimizer restore.

```sh
# On one device
python -m marin_moe.eval --checkpoint "$CHECKPOINT" --eval-manifest "$MARIN_STAGE/eval_manifest.json"
python -m marin_moe.eval --checkpoint "$CHECKPOINT" --levanter-eval-manifest "$MARIN_STAGE/levanter_manifest.json"
```

To distribute evaluation, replace `python` with `torchrun --nproc-per-node=N` using the original rank count. Add `--marin-eval-compat` to the native command to also report the historical approximate score. See [DATA.md](DATA.md) for the separate Levanter stage and the parity checks.

Run `python scripts/check_kl.py --strict` for a tiny CPU reference comparison of training logits and uncached prefix predictions. [DATA.md](DATA.md#check-training-and-prefix-inference) has the checkpoint command and the scope of the check.

## Tests

```sh
python -m pip install -e '.[data,test]'
OMP_NUM_THREADS=1 python -m pytest -q
```

The [tiny loop and trainer](tests/test_train_cli.py) must end with bit-identical weights, router buffers, gradients and optimizer state on the same CPU runtime. We also compare those bytes after a checkpoint restart, both [locally](tests/test_train.py) and [across two ranks](tests/test_distributed.py). When comparing different attention implementations or splitting a sequence across ranks, the order of floating-point operations can change, so those tests use tolerances.

I compared this trainer with an earlier development version on one H200 with PyTorch 2.15 and CUDA 13.2. After each of three deterministic R2 steps on staged data, the loss, weights, router buffers, gradients and optimizer tensors matched byte for byte. This checks the update on one device. The full R2 run used four.

On four H200s, R2 restored the checkpoint exactly, but the next update differed by default. With deterministic kernels the next update matched byte for byte. These comparisons depend on the hardware and software versions.

The [CUDA test](tests/test_cuda.py) checks save, restore, the next update and prefix predictions on a two-layer model. Run it on one Hopper GPU with PyTorch 2.15 and FlashAttention 3 installed.

```sh
CUBLAS_WORKSPACE_CONFIG=:4096:8 python -m pytest -q -rs tests/test_cuda.py
```

## Credits

Thanks to the [Marin team](https://github.com/marin-community/marin) for publishing the recipe and reference runs. My code is [MIT licensed](LICENSE). See [NOTICE](NOTICE) for upstream attribution and [DATA.md](DATA.md) for dataset sources.
