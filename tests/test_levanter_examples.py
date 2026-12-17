"""CPU examples captured from marin-community/marin@923b10e70ca5af3f41ca88112f6de14d50753302.

Marin tokenize_batches_with_id -> TreeCache -> Grug build_tagged_evaluator
(JAX 0.10.1, tokenizers 0.22.2, Llama-3.1 tokenizer blob f916e71031fa).
Two synthetic domains, 8 positions, batch 2, max_eval_batches 2.
"""

import json
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from marin_moe.data import (
    levanter_eval_batches,
    load_eval_manifest,
    load_levanter_manifest,
)
from marin_moe.eval import evaluate_suites
from scripts import stage_marin_data as stage


B, E = 128000, 128001
# "", "a ", "b\t", "z  ", "雪\n", "x<|end_of_text|>q<|begin_of_text|>",
# "ok", "É😀", "   ", "hello world", "tail", "drop me"
A_DOCS = [
    [B, 220, E],
    [B, 64, 256, E],
    [B, 65, 3762, E],
    [B, 89, 262, E],
    [B, 105686, 198, 220, E],
    [B, 87, E, 80, B, 220, E],
    [B, 564, 220, E],
    [B, 27887, 76460, 222, 220, E],
    [B, 257, E],
    [B, 15339, 1917, 220, E],
    [B, 14928, 220, E],
    [B, 6861, 757, 220, E],
]
# "a", " \t ", "q\r\n"
B_DOCS = [[B, 64, 220, E], [B, 7163, 256, E], [B, 80, 319, 220, E]]


def _batches(docs, **kwargs):
    source = SimpleNamespace(tokens=np.concatenate(docs))
    return list(levanter_eval_batches(source, seq_len=8, batch_size=2, **kwargs))


def test_jax_tagged_examples_and_loss_normalization():
    a, b = [_batches(docs, max_examples=4) for docs in (A_DOCS, B_DOCS)]
    assert (len(a), len(b)) == (2, 1)  # 54 tokens capped at 32, 13 truncated to 8.
    batches = a + b
    for batch in batches:
        batch.metadata.check_packing()
        batch.metadata.check_continuation()
        assert batch.levanter_equiv_tokens is None
    assert torch.cat([x.input_ids for x in batches]).tolist() == [
        [B, 220, E, B, 64, 256, E, B],
        [65, 3762, E, B, 89, 262, E, B],
        [105686, 198, 220, E, B, 87, E, 80],
        [B, 220, E, B, 564, 220, E, B],
        [B, 64, 220, E, B, 7163, 256, E],
        [0] * 8,
    ]
    targets = torch.cat([x.target_ids for x in batches])
    assert targets.tolist() == [
        [220, E, B, 64, 256, E, B, -100],
        [3762, E, B, 89, 262, E, B, -100],
        [198, 220, E, B, 87, E, 80, -100],
        [220, E, B, 564, 220, E, B, -100],
        [64, 220, E, B, 7163, 256, E, -100],
        [-100] * 8,
    ]
    segments = torch.cat([x.metadata.is_bos for x in batches]).cumsum(1) - 1
    assert segments.tolist() == [
        [0, 0, 0, 1, 1, 1, 1, 2],
        [0, 0, 0, 1, 1, 1, 1, 2],
        [0, 0, 0, 0, 1, 1, 1, 2],
        [0, 0, 0, 1, 1, 1, 1, 2],
        [0, 0, 0, 0, 1, 1, 1, 1],
        [-1] * 8,  # PyTorch padding has no valid segments.
    ]

    class Replay(torch.nn.Module):
        # Summed per-row losses from the same JAX FP32 run (d=16, one layer,
        # 2 query heads, 1 KV head, 4 experts, top-2, PKO and long RoPE on).
        losses = iter(
            [82.1666002274, 82.2038173676, 82.4519166946, 82.3263273239, 82.0639619827]
        )

        def forward(self, ids, metadata, *, targets):
            nll = sum(next(self.losses) for row in targets if (row != -100).any())
            return SimpleNamespace(nll=nll)

    # For the production cap, trim only documents beyond our four toy rows.
    sources = {
        "a": SimpleNamespace(tokens=np.concatenate(A_DOCS[:8])),
        "b": SimpleNamespace(tokens=np.concatenate(B_DOCS)),
    }
    reports = dict(
        evaluate_suites(
            Replay(),
            {},
            levanter_suites={"paloma": sources},
            seq_len=8,
            batch_size=2,
            bos_id=B,
            eos_id=E,
        )
    )
    assert set(reports) == {"paloma_levanter"}
    report = reports["paloma_levanter"]
    for key, count, nats in (("a", 28, 11.7553100586), ("b", 7, 11.7234239578)):
        assert report["domains"][key]["tokens"] == count
        assert report["domains"][key]["nats_per_token"] == pytest.approx(nats, abs=2e-6)
    assert report["macro"] == pytest.approx(11.7393665314, abs=2e-6)


def test_levanter_global_cap_and_fully_padded_rank():
    batches = [
        _batches(A_DOCS, max_examples=5, rank=r, world_size=2, pad_id=E)
        for r in range(2)
    ]
    assert [len(shard) for shard in batches] == [2, 2]
    ordered = [b for step in zip(*batches) for b in step]
    ids = torch.cat([b.input_ids[b.metadata.is_valid] for b in ordered])
    assert ids.tolist() == np.concatenate(A_DOCS)[:40].tolist()
    assert not ordered[-1].metadata.is_valid.any()
    assert (ordered[-1].target_ids == -100).all()
    assert not ordered[-1].metadata.is_eos.any()
    assert _batches(A_DOCS[:1]) == []
    assert _batches(B_DOCS, max_examples=0) == []
    with pytest.raises(ValueError, match="BOS/EOS"):
        _batches([[4, 5, 6] * 3])


def test_levanter_long_record_split_points():
    # BatchTokenizer starts searching at 10k characters and keeps the matched
    # whitespace with the next piece. The HF wrapper then splits 25k runs.
    a = "雪" * 10_000 + "\x1c"
    b = "x" * 25_000
    text = a + "\u3000" + b + "tail <|end_of_text|>"
    assert list(stage._levanter_pieces(text)) == [
        a,
        "\u3000",
        b,
        "tail",
        " <|end_of_text|>",
    ]


def test_staging_specials_and_spaces(tmp_path, monkeypatch):
    from tokenizers import Tokenizer, models

    vocab = {
        "[UNK]": 0,
        "<|begin_of_text|>": 1,
        "<|end_of_text|>": 2,
        " ": 3,
        "a  ": 4,
        "x": 5,
    }
    tokenizer = Tokenizer(models.WordLevel(vocab, unk_token="[UNK]"))
    tokenizer.add_special_tokens(list(vocab)[1:3])
    path = tmp_path / "tokenizer.json"
    tokenizer.save(str(path))
    monkeypatch.setattr(stage, "_WORKER", None)
    monkeypatch.setattr(stage, "VOCAB_SIZE", len(vocab))
    monkeypatch.setattr(stage, "BOS_ID", 1)
    monkeypatch.setattr(stage, "EOS_ID", 2)
    stage._init_tokenizer(path, levanter=True)
    assert stage._encode_levanter_batch(["", "a ", "x<|end_of_text|>"]) == [
        [1, 3, 2],
        [1, 4, 2],
        [1, 5, 2, 3, 2],
    ]
    stage._init_tokenizer(path)
    assert stage._encode_batch(["x<|end_of_text|>"]) == [[0]]


def test_levanter_manifest_is_isolated_and_relocatable(tmp_path, monkeypatch):
    monkeypatch.setattr(stage, "iter_hf_documents", lambda *a, **k: iter(["", "a "]))
    monkeypatch.setattr(
        stage, "iter_uncheatable_documents", lambda *a, **k: iter(["a "])
    )
    out = tmp_path / "stage"
    out.mkdir()
    args = SimpleNamespace(output_dir=out, cache_dir=tmp_path / "cache", resume=False)
    originals = ["eval_manifest.json", "manifest_branch_a.json", "staging_summary.json"]
    for name in originals:
        (out / name).write_text("{}")

    def encode(batches):
        for batch in batches:
            yield [[B, 220, E] if not doc else [B, 64, 256, E] for doc in batch]

    stage._stage_levanter(args, encode, None)
    args.resume = True
    stage._stage_levanter(args, lambda _: pytest.fail("unexpected encoding"), None)
    out = out.rename(tmp_path / "moved")
    assert all((out / name).read_text() == "{}" for name in originals)
    path = out / "levanter_manifest.json"
    suites = load_levanter_manifest(path)
    assert list(suites["paloma"]) == list(stage.PALOMA_CONFIGS)
    assert tuple(suites["uncheatable"]) == stage.UNCHEATABLE_DOMAINS
    assert suites["paloma"]["ptb"][0] == [B, 220, E]
    with pytest.raises(ValueError, match="identity overlap"):
        load_levanter_manifest(path, train_sources=suites["uncheatable"])
    with pytest.raises(ValueError):
        load_eval_manifest(path)
    with pytest.raises(ValueError, match="Levanter"):
        load_levanter_manifest(out / "eval_manifest.json")
    # Relabeling boundary-inclusive payloads as content would add a second BOS.
    native = out / "wrong.json"
    native.write_text(json.dumps(json.loads(path.read_text())["suites"]))
    with pytest.raises(ValueError, match="Incompatible native"):
        load_eval_manifest(native)
    meta = out / "levanter_paloma_ptb.meta.json"
    content = json.loads(meta.read_text())
    content["identity"]["boundaries"] = "content-only"
    meta.write_text(json.dumps(content))
    with pytest.raises(ValueError, match="Incompatible Levanter"):
        load_levanter_manifest(path)
