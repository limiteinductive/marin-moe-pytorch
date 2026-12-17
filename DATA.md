# Marin pretraining and evaluation data

Both reported PyTorch runs used the same nine-source training mixture throughout training, including after the 80% checkpoint. The staging seed and the reported training seed are both 42. The 15.8B target is the number of **content tokens staged**. R1 and R2 consume about 1.44B and 4.42B packed input positions respectively, including document boundary tokens. [Run results](results.json)

## Stage the data

Run from the repository root on Linux or macOS. Staging is CPU-only and needs the `data` install extra. The default run stages the two evaluation suites first and uses them when filtering training documents. Accept the terms for [Paloma](https://huggingface.co/datasets/allenai/paloma) and [StarCoderData](https://huggingface.co/datasets/bigcode/starcoderdata) with your Hugging Face account. Authenticate with `hf auth login` or set `HF_TOKEN`. Hugging Face hosts the tokenizer and several corpora. Common Crawl and GitHub host the other inputs.

```sh
python -m pip install -e '.[data]'
export MARIN_STAGE="$PWD/marin-data"
export MARIN_CACHE="$PWD/marin-cache"

python scripts/stage_marin_data.py \
    --output-dir "$MARIN_STAGE" --cache-dir "$MARIN_CACHE" \
    --suites all --train-tokens 15800000000 --resume
```

Small staging runs still need enough tokens to cover the nine sources. The stager checks the requested mixture before downloading anything. For a small end-to-end example, use [Holmes](scripts/holmes.py).

The token payload alone is about **63.2 GB** (58.9 GiB) at the full training target, with additional space for offsets, evaluation data and whole-document quota overshoot. Allow roughly **100 GB free** on a local disk as a starting point. The cache holds the index, tokenizer, benchmark archive and pilot estimates. A Parquet shard is downloaded temporarily into the cache, and a source rebuild can hold both the old and new payloads until replacement. Raw upstream transfer is separate from the final disk size. Use `--workers` to limit tokenizer processes on memory-constrained machines.

You can also stage the held-out data first and reuse the directory for training.

```sh
python scripts/stage_marin_data.py \
    --output-dir "$MARIN_STAGE" --cache-dir "$MARIN_CACHE" \
    --suites eval --resume

python scripts/stage_marin_data.py \
    --output-dir "$MARIN_STAGE" --cache-dir "$MARIN_CACHE" \
    --suites train --train-tokens 15800000000 --resume
```

Train-only staging in a fresh directory has no evaluation documents to check. Staging eval afterward verifies any existing training payload against the new eval before publishing the eval manifest. Use `--suites all` to rebuild training with evaluation exclusions when needed. `--resume` verifies the stored source identity, hashes and offsets before reusing a payload. It restarts an interrupted source from the beginning.

Use `$MARIN_STAGE/manifest_branch_a.json` as the trainer's `--manifest` and `$MARIN_STAGE/eval_manifest.json` as its `--eval-manifest`. Each points to little-endian int32 token streams and int64 NumPy offset arrays. The paths in newly generated manifests are relative to the manifest directory. Copy that directory as a unit, including the metadata files. Exact checkpoint resume checks the resolved paths, sizes and modification times of the original data files along with the stream topology. Keep those stable across a resume.

## Sources and ordering

- **Tokenizer.** `NousResearch/Meta-Llama-3.1-8B@1f47e50cdbe8`. Staging writes content IDs. Packing inserts BOS 128000 and EOS 128001 and records their positions in metadata. Literal special-token spellings in raw text are encoded as ordinary text. [Tokenizer revision](https://huggingface.co/NousResearch/Meta-Llama-3.1-8B/tree/1f47e50cdbe8)
- **Nemotron-CC.** Seven buckets with relative weights `hq_actual=0.91351`, `hq_synth=2.72`, `medium_high=0.82471`, `medium=3.38`, `medium_low=1.54`, `low_actual=0.70123` and `low_synth=0.62771`. The stager uses the Common Crawl `data-jsonl.paths.gz` index, stratifies by subkind and crawl dump, and keeps the original training shard subset for the two high-quality buckets. The live index has no immutable release pin in this recipe. The staged metadata records a SHA-256 of its normalized shard list. [Nemotron-CC](https://huggingface.co/datasets/nvidia/Nemotron-CC) · [Common Crawl index](https://data.commoncrawl.org/contrib/Nemotron/Nemotron-CC/data-jsonl.paths.gz)
- **StarCoderData.** `bigcode/starcoderdata@9fc30b578ced` train Parquet, using the `content` column and a relative weight of 0.25. Language quotas use estimated token volume. The historical shard subset is retained for Python, C++, Rust, JavaScript and Go. [StarCoderData revision](https://huggingface.co/datasets/bigcode/starcoderdata/tree/9fc30b578ced)
- **Proof-Pile 2.** `EleutherAI/proof-pile-2@901a9273a770` train shards, using `text` and a relative weight of 0.055. The internal arXiv, OpenWebMath and Algebraic Stack weights are 29.0, 14.7 and 11.0. Algebraic Stack language quotas use estimated token volume. [Proof-Pile 2 revision](https://huggingface.co/datasets/EleutherAI/proof-pile-2/tree/901a9273a770)
- **Paloma.** `allenai/paloma@65cd6fc59dba` validation files for 16 domains, read in sorted shard order using `text`. The `4chan` metric uses the `4chan_meta_sep` configuration. [Paloma revision](https://huggingface.co/datasets/allenai/paloma/tree/65cd6fc59dba)
- **Uncheatable.** `185c463882a8ae0f203e51ae5852d8cf4fe299cf`. The seven September 1–14, 2025 domain arrays contain English Wikipedia, Python and C++ GitHub, BBC News, physics and computer science arXiv, and English AO3. Staging preserves the order within each array. [Uncheatable revision](https://github.com/ziqing-huang/uncheatable_eval/tree/185c463882a8ae0f203e51ae5852d8cf4fe299cf)

Staging samples bounded shard prefixes or Parquet row groups to estimate token density. It allocates token quotas to the strata and retains complete documents, so quotas can overshoot slightly. The training stream deterministically permutes document indices and assigns them to virtual lanes. The lane count is the global batch size. Rank count changes which lanes a process owns, while the global stream order stays fixed for a given payload, global batch size and seed.

## Reproducibility limits

The repository contains the staging recipe, and the upstream datasets retain their own access terms and licenses. A fresh stage can differ from the original payload if the Common Crawl index or served files change. Keep `staging_summary.json` to compare token and offset hashes across your runs. This release does not include the original payloads or their hashes. The evaluation exclusion pass hashes complete tokenized documents. Near duplicates, substrings and broader benchmark contamination are outside that check.

## Evaluation modes

Run `python -m marin_moe.eval --checkpoint "$CHECKPOINT"` with either or both manifest flags below. A single process can read all shards. To distribute scoring, use `torchrun --nproc-per-node=N -m marin_moe.eval` with the original rank count. The evaluator loads the model from a completed checkpoint directory without opening the training data or restoring the optimizer.

- **Native** (`--eval-manifest "$MARIN_STAGE/eval_manifest.json"`) scores prediction targets within documents and divides by the scored target count.
- **Historical Marin-style** (add `--marin-eval-compat` to the native command) also scores capped flat windows, up to 4,096 per domain, with an approximate Levanter denominator. Within each window it counts EOS to BOS and an estimated extra space at each document boundary without adding any loss for those tokens. Training skips EOS to BOS. This approximation can make the reported loss look better, especially on short documents. The 144 token IDs that merge with an appended space are [computed from the pinned tokenizer](marin_moe/data.py) and bundled for offline scoring. Reports end in `_marin_compat`.
- **Levanter** (`--levanter-eval-manifest "$MARIN_STAGE/levanter_manifest.json"`) prepends BOS and tokenizes the text with an appended space and EOS, with special tokens enabled. It scores every next-token pair within each full window, including EOS to BOS. Attention resets after every EOS. Each domain mean uses the scored target count. The suite macro averages domain means in FP32. Reports end in `_levanter`.

All three modes block attention across documents. The original results show the historical approximate and native scores.

**What the Levanter score measures here.** Training predicts EOS, but never asks the model to predict BOS from EOS. The EOS input embedding gets no gradient in this recipe. The router still counts EOS for balancing. The Levanter protocol tests that untrained transition and also adds a space before EOS. This makes its score useful for checking the upstream protocol, but a change in the score can reflect how often documents end. Use native evaluation to track the objective this trainer optimized.

### Stage and verify Levanter evaluation data

Run this stage separately from `--suites all`, using the same environment and dataset access as above.

```sh
python scripts/stage_marin_data.py \
    --output-dir "$MARIN_STAGE" --cache-dir "$MARIN_CACHE" \
    --suites levanter --resume
python -m tests.test_levanter "$MARIN_STAGE/levanter_manifest.json"
```

On CPU, the staged input IDs, document offsets, packed input IDs, segment IDs, targets and masks matched the pinned JAX reference by hash across 23 domains, 161,995 documents and 65,745,225 scored targets at sequence length 4,096. The fingerprint maps the masked final target in each row to the PyTorch ignore index. [Reference pins and hashes](tests/test_levanter.py)

With copied weights on a synthetic two-domain fixture, a one-layer FP32 model matched both domain means and the macro score. Individual cross-entropies differed by at most 3.82e-6 nats. The fixture and hashes cover CPU inputs and a small scoring comparison. Full scoring of the historical checkpoints with the Levanter stage and GPU bitwise agreement remain unverified. [Synthetic examples](tests/test_levanter_examples.py)

### Check training and prefix inference

```sh
# Tiny reference model on CPU
python scripts/check_kl.py --strict

# Marin checkpoint on one device
python scripts/check_kl.py --checkpoint "$CHECKPOINT" --full-window --strict
```

To split the model across devices, replace `python` with `torchrun --nproc-per-node=N` using the original rank count. The [script](scripts/check_kl.py) captures the logits passed to training cross-entropy on a packed row. It then predicts one token at a time from each document’s prefix, without a cache or access to future tokens. It reports KL divergence, maximum logit error, top-1 changes and differences in expert selections. With `--strict`, any changed logit byte or expert ID fails the check. Even a constant shift of all logits can leave KL at zero.

With no checkpoint the script uses the token-by-token CPU reference backend and checks eight predictions on two short documents. On a CPU checkpoint using the default fast backend, changing the prefix length can change how matrix products round. Even with deterministic kernels, `--strict` can then fail. `--full-window` samples 70 positions across three synthetic documents packed into 4,096 tokens. To test an ordinary checkpoint with deterministic kernels, add `--deterministic`. Checkpoints trained with that flag enable it automatically.

On one H200, the default kernels changed 26 of 70 logit rows and 6 of 560 layer routing decisions on an R2 checkpoint. No top-1 prediction changed. A deterministic R2 checkpoint after three updates matched every logit byte and expert choice at all 70 positions. This check covers the model’s uncached forward pass. Cached decoding, external serving engines and other input shapes need their own checks.
