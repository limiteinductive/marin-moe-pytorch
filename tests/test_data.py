import copy

import pytest
import torch

from marin_moe.data import (
    load_levanter_tokenizer,
    BatchPrefetch,
    PackedDocumentStream,
    evaluation_batches,
    marin_eval_batches,
    trailing_whitespace_token_ids,
)


def _assert_same_batch(actual, expected):
    torch.testing.assert_close(actual.input_ids, expected.input_ids)
    torch.testing.assert_close(actual.target_ids, expected.target_ids)
    for field in ("is_valid", "is_bos", "is_eos"):
        torch.testing.assert_close(
            getattr(actual.metadata, field), getattr(expected.metadata, field)
        )
    assert actual.levanter_equiv_tokens == expected.levanter_equiv_tokens


def test_split_document_keeps_shift_and_explicit_boundary_metadata():
    stream = PackedDocumentStream(
        {"example": [[1, 5, 6, 7, 2, 8]]}, seq_len=4, bos_id=1, eos_id=2
    )
    batch = stream.batch(2)
    assert batch.input_ids.tolist() == [[1, 1, 5, 6], [7, 2, 8, 2]]
    assert batch.target_ids.tolist() == [[1, 5, 6, 7], [2, 8, 2, -100]]
    assert batch.metadata.is_bos.tolist() == [[True, False, False, False]] * 2
    assert batch.metadata.is_eos.tolist() == [[False] * 4, [False, False, False, True]]
    assert batch.metadata.is_valid.all()


def test_global_lanes_and_prefetched_resume():
    sources = {
        "web": [[10 + i] * (i % 9 + 1) for i in range(19)],
        "code": [[30 + i] * (i % 6 + 1) for i in range(17)],
    }

    def stream(rank, world_size):
        return PackedDocumentStream(
            sources,
            {"web": 2.0, "code": 1.0},
            seed=42,
            stream_tag="branch_a",
            seq_len=11,
            rank=rank,
            world_size=world_size,
            global_bs=4,
        )

    global_stream = stream(0, 1)
    for rank in range(2):
        local = stream(rank, 2)
        ref = stream(0, 1)
        for _ in range(5):
            full = ref.batch(4)
            shard = local.batch(2)
            keys = ("is_valid", "is_bos", "is_eos")
            sl = slice(rank * 2, (rank + 1) * 2)
            assert torch.equal(shard.input_ids, full.input_ids[sl])
            assert torch.equal(shard.target_ids, full.target_ids[sl])
            assert all(
                torch.equal(getattr(shard.metadata, k), getattr(full.metadata, k)[sl])
                for k in keys
            )

    reference = stream(0, 1)
    prefetch = BatchPrefetch(global_stream, 4)
    try:
        for _ in range(5):
            _assert_same_batch(prefetch.next(), reference.batch(4))
        consumed = copy.deepcopy(prefetch.consumed)
    finally:
        prefetch.close()
    assert global_stream.state_dict() == consumed
    resumed = stream(0, 1)
    resumed.load_state_dict(consumed)
    _assert_same_batch(resumed.batch(4), reference.batch(4))
    with pytest.raises(ValueError, match="topology"):
        stream(0, 2).load_state_dict(consumed)


def test_clean_eval_scores_all_targets_and_masks_padding():
    source = [[5, 6, 7, 8, 9], [10, 11]]
    opts = dict(seq_len=3, batch_size=1, world_size=2, bos_id=1, eos_id=2)
    a, b = [list(evaluation_batches(source, rank=rank, **opts)) for rank in (0, 1)]
    assert len(a) == len(b) == 2
    targets = [
        target
        for pair in zip(a, b)
        for batch in pair
        for target in batch.target_ids.flatten().tolist()
        if target != -100
    ]
    assert targets == [5, 6, 7, 8, 9, 2, 10, 11, 2]
    assert not b[-1].metadata.is_valid.any()


def test_marin_compat_merges_only_single_token_whitespace():
    class Tokenizer:
        def get_vocab(self):
            return {"a": 5, "b": 6, "c": 7}

        def decode(self, ids, *, skip_special_tokens):
            return {5: "a ", 6: "b\t", 7: "c"}[ids[0]]

        def encode(self, text, *, add_special_tokens):
            return [8] if text == "a  " else [6, 9]

    merged = trailing_whitespace_token_ids(Tokenizer())
    assert merged == {5}
    batches = list(
        marin_eval_batches(
            [[5], [6], [7]] * 3,
            seq_len=7,
            batch_size=1,
            bos_id=1,
            eos_id=2,
            max_examples=1,
            trailing_ws_token_ids=merged,
        )
    )
    assert len(batches) == 1
    batch = batches[0]
    assert batch.input_ids.tolist() == [[1, 5, 2, 1, 6, 2, 1]]
    assert batch.target_ids.tolist() == [[5, 2, -100, 6, 2, -100, -100]]
    assert batch.levanter_equiv_tokens == 7


@pytest.mark.parametrize("bad_marker", ["padding", "missing_eos", "missing_bos"])
def test_packing_validates_transitions_even_with_internal_padding(bad_marker):
    from marin_moe.packing import TokenMetadata

    valid = torch.tensor([True, True, False, True])
    bos = torch.tensor([True, False, False, True])
    eos = torch.tensor([False, True, False, True])
    TokenMetadata(valid, bos, eos).check_packing()
    if bad_marker == "padding":
        bos[2] = True
    elif bad_marker == "missing_eos":
        eos[1] = False
    else:
        bos[3] = False
    with pytest.raises(ValueError, match="BOS"):
        TokenMetadata(valid, bos, eos).check_packing()


def test_levanter_targets_change_only_which_pairs_are_scored():
    # Row one contains an EOS → BOS pair and cuts the second document.
    # Row two starts mid-document. Its final EOS has no in-row successor.
    options = dict(sources={"web": [[3, 4]]}, seq_len=6, bos_id=1, eos_id=2)
    original = PackedDocumentStream(**options).batch(2)
    changed = PackedDocumentStream(**options, levanter_targets=True).batch(2)
    assert changed.input_ids.tolist() == [[1, 3, 4, 2, 1, 3], [4, 2, 1, 3, 4, 2]]
    assert original.target_ids.tolist() == [
        [3, 4, 2, -100, 3, 4],
        [2, -100, 3, 4, 2, -100],
    ]
    assert changed.target_ids.tolist() == [[3, 4, 2, 1, 3, -100], [2, 1, 3, 4, 2, -100]]
    assert torch.equal(original.input_ids, changed.input_ids)
    for key in ("is_valid", "is_bos", "is_eos"):
        assert torch.equal(
            getattr(original.metadata, key), getattr(changed.metadata, key)
        )
    changed.metadata.check_packing()
    changed.metadata.check_continuation()
    assert changed.levanter_equiv_tokens is None


def test_legacy_checkpoints_require_original_targets():
    options = dict(sources={"web": [[3, 4]] * 2}, seq_len=6, global_bs=2)
    original = PackedDocumentStream(**options)
    original.batch(2)
    legacy = original.state_dict()
    for state in [legacy, *legacy["lanes"]]:
        del state["levanter_targets"]
    resumed = PackedDocumentStream(**options)
    resumed.load_state_dict(legacy)
    _assert_same_batch(resumed.batch(2), original.batch(2))

    changed = PackedDocumentStream(**options, levanter_targets=True)
    with pytest.raises(ValueError, match="targets changed"):
        changed.load_state_dict(legacy)
    with pytest.raises(ValueError, match="targets changed"):
        original.load_state_dict(changed.state_dict())


def test_retokenize_whole_documents_and_resume_mid_document():
    from types import SimpleNamespace

    # Synthetic record containing a literal EOS and a trailing space.
    # The extra space merges into ID 256. No truncation or per-row re-encoding.
    class Tokenizer:
        def decode(self, ids, *, skip_special_tokens):
            assert ids == [64, 27, 91, 408, 3659, 4424, 91, 29, 65, 220]
            assert not skip_special_tokens
            return "a<|end_of_text|>b "

        def encode(self, text, *, add_special_tokens):
            assert text == "a<|end_of_text|>b  <|end_of_text|>"
            assert not add_special_tokens
            return SimpleNamespace(ids=[64, 128001, 65, 256, 128001])

    options = dict(
        sources={"web": [[64, 27, 91, 408, 3659, 4424, 91, 29, 65, 220]] * 2},
        seq_len=4,
        global_bs=2,
    )
    stream = PackedDocumentStream(**options, levanter_tokenizer=Tokenizer())
    first = stream.batch(2)
    assert first.input_ids.tolist() == [[128000, 64, 128001, 65]] * 2
    assert first.metadata.is_bos.tolist() == [[True, False, False, True]] * 2
    assert first.target_ids.tolist() == [[64, 128001, 65, -100]] * 2
    saved = stream.state_dict()
    restored = PackedDocumentStream(**options, levanter_tokenizer=Tokenizer())
    restored.load_state_dict(saved)
    second = restored.batch(2)
    assert second.input_ids.tolist() == [[256, 128001, 128000, 64]] * 2
    _assert_same_batch(second, stream.batch(2))
    with pytest.raises(ValueError, match="tokenization changed"):
        PackedDocumentStream(**options, levanter_targets=True).load_state_dict(saved)


def test_train_tokenizer_requires_pinned_bytes(tmp_path):
    pytest.importorskip("tokenizers")
    path = tmp_path / "tokenizer.json"
    path.write_text("{}")
    with pytest.raises(ValueError, match="Expected tokenizer.json"):
        load_levanter_tokenizer(path)
