import io
import json
from pathlib import Path
import shutil
import tarfile
from types import SimpleNamespace

import pytest

from marin_moe.data import load_eval_manifest, load_manifest
from scripts import stage_marin_data as stage


def _encode(batches):
    for batch in batches:
        yield [list(map(int, text.split())) for text in batch]


def test_stage_train_and_eval_offline(tmp_path, monkeypatch):
    cache = tmp_path / "cache"
    cache.mkdir()
    output = tmp_path / "stage"
    output.mkdir()
    paths = [
        stage.CC_BASE + f"{marker}CC-MAIN-2024-01/shard-{i}.jsonl.zstd"
        for marker in stage.CC_MARKERS.values()
        for i in range(2)
    ]
    proof_paths = (
        "arxiv/train/shard.jsonl.zst",
        "open-web-math/train/shard.jsonl.zst",
        "algebraic-stack/train/python1.jsonl.zst",
    )
    starcoder_paths = (
        "agda/train-0.parquet",
        "python/train-0.parquet",
        "python/train-1.parquet",
    )
    monkeypatch.setattr(stage, "fetch_cc_paths", lambda *_: paths)
    monkeypatch.setattr(stage, "pilot_stream", lambda *_: (100, 25, 100))
    monkeypatch.setattr(stage, "pilot_hf", lambda *_: (100, 25, 100))
    monkeypatch.setattr(
        stage,
        "_hf_shards",
        lambda dataset, *_, metadata: dict.fromkeys(
            starcoder_paths if dataset == stage.STARCODER else proof_paths, 100
        ),
    )
    # Override only the production token floor to keep the real quotas, source
    # validation and staging loop small enough for a unit test.
    real_allocate = stage.allocate_targets
    monkeypatch.setattr(
        stage,
        "allocate_targets",
        lambda weights, total, *, min_tokens=1: real_allocate(
            weights, total, min_tokens=min_tokens
        ),
    )

    def train_docs():
        yield "88 89"
        for i in range(5000):
            yield f"20 21 22 {i + 100}"

    def hf_docs(dataset, *_args, **_kwargs):
        if dataset == stage.PALOMA:
            return iter(("88 89", "90 91"))
        return train_docs()

    monkeypatch.setattr(stage, "iter_cc_documents", lambda _paths: train_docs())
    monkeypatch.setattr(stage, "iter_hf_documents", hf_docs)
    monkeypatch.setattr(
        stage, "iter_uncheatable_documents", lambda *_: iter(("92 93",))
    )
    args = SimpleNamespace(
        output_dir=output,
        cache_dir=cache,
        suites="all",
        train_tokens=20_000,
        resume=False,
    )

    first = stage._stage(args, _encode, None)
    assert first["seed"] == 42
    assert len(first["sources"]) == 9 + 16 + 7
    assert (
        sum(
            first["sources"][name]["excluded_eval_documents"]
            for name in stage.TRAIN_NAMES
        )
        > 0
    )
    train_manifest = output / stage.MANIFESTS["train"]
    metadata = json.loads(train_manifest.read_text())
    assert all(
        not Path(cfg["path"]).is_absolute() for cfg in metadata["sources"].values()
    )

    def unexpected_encoding(_):
        pytest.fail("Committed payloads should be reused")

    args.resume = True
    assert stage._stage(args, unexpected_encoding, None) == first

    # No changes to the manifest are needed after moving all its artifacts.
    moved = tmp_path / "moved"
    shutil.move(output, moved)
    train, weights = load_manifest(moved / stage.MANIFESTS["train"])
    assert set(train) == set(weights) == stage.TRAIN_NAMES
    assert all([88, 89] not in [s[i] for i in range(len(s))] for s in train.values())
    evals = load_eval_manifest(moved / stage.MANIFESTS["eval"], train_sources=train)
    assert evals["paloma"]["4chan"][0] == [88, 89]
    assert evals["uncheatable"]["github_python"][0] == [92, 93]

    # Same dimensions and tokenizer, wrong domain under the displayed label.
    manifest = moved / stage.MANIFESTS["eval"]
    mislabeled = json.loads(manifest.read_text())
    mislabeled["paloma"]["ptb"] = mislabeled["paloma"]["4chan"]
    manifest.write_text(json.dumps(mislabeled))
    with pytest.raises(ValueError, match="paloma/ptb.*configuration"):
        load_eval_manifest(manifest)

    sidecar = moved / "hq_actual.meta.json"
    malformed = json.loads(sidecar.read_text())
    malformed["identity"]["tokenizer_revision"] = "other"
    sidecar.write_text(json.dumps(malformed))
    with pytest.raises(ValueError, match="hq_actual.*tokenizer"):
        load_manifest(moved / stage.MANIFESTS["train"])

    malformed["identity"]["tokenizer_revision"] = stage.TOKENIZER_REVISION
    malformed["diversity"]["secondary_group_tvd"] = 0.75
    sidecar.write_text(json.dumps(malformed))
    with pytest.raises(ValueError, match="hq_actual.*diversity metrics"):
        load_manifest(moved / stage.MANIFESTS["train"])


def test_uncheatable_uses_ordered_pinned_array(tmp_path, monkeypatch):
    archive = tmp_path / "fixture.tar.gz"
    with tarfile.open(archive, "w:gz") as file:
        for name, rows in (
            ("github_python_20250901to20250914.json", ["z", "", "a"]),
            ("github_python_20240901to20240914.json", ["old"]),
            ("github_cpp_20250901to20250914.json", [{"text": "bad shape"}]),
        ):
            raw = json.dumps(rows).encode()
            member = tarfile.TarInfo(f"pinned/data/{name}")
            member.size = len(raw)
            file.addfile(member, io.BytesIO(raw))
    monkeypatch.setattr(stage, "_download", lambda *_: archive)
    assert list(stage.iter_uncheatable_documents("github_python", tmp_path)) == [
        "z",
        "a",
    ]
    with pytest.raises(ValueError, match="ordered array of strings"):
        list(stage.iter_uncheatable_documents("github_cpp", tmp_path))


def test_resume_rebuilds_source_with_same_size_corruption(tmp_path):
    expected = [[1, 2, 3], [4, 5]]
    config = stage.write_source(
        tmp_path,
        "eval",
        map(lambda ids: " ".join(map(str, ids)), expected),
        _encode,
        {"fixture": True},
    )
    data = Path(config["path"])
    old = data.read_bytes()
    data.write_bytes(bytes(len(old)))
    assert stage.validate_source(tmp_path, "eval", {"fixture": True}) is None
    stage.write_source(
        tmp_path,
        "eval",
        iter(["1 2 3", "4 5"]),
        _encode,
        {"fixture": True},
        resume=True,
    )
    assert data.read_bytes() == old


def test_tokenizer_treats_literal_boundaries_as_text(tmp_path, monkeypatch):
    from tokenizers import Tokenizer, models

    vocab = {"[UNK]": 0, "<|begin_of_text|>": 1, "<|end_of_text|>": 2}
    tokenizer = Tokenizer(models.WordLevel(vocab, unk_token="[UNK]"))
    tokenizer.add_special_tokens(list(vocab)[1:])
    path = tmp_path / "tokenizer.json"
    tokenizer.save(str(path))
    monkeypatch.setattr(stage, "VOCAB_SIZE", 3)
    monkeypatch.setattr(stage, "BOS_ID", 1)
    monkeypatch.setattr(stage, "EOS_ID", 2)
    monkeypatch.setattr(stage, "_WORKER", None, raising=False)
    stage._init_tokenizer(path)
    assert stage._encode_batch(["<|begin_of_text|><|end_of_text|>"]) == [[0]]


@pytest.mark.parametrize("budget", ["1000", "18000000", "64000000"])
def test_impossible_mix_fails_before_staging(tmp_path, capsys, budget):
    with pytest.raises(SystemExit, match="2"):
        stage.main(
            [
                "--output-dir",
                str(tmp_path / "out"),
                "--cache-dir",
                str(tmp_path / "cache"),
                "--train-tokens",
                budget,
            ]
        )
    assert "Increase --train-tokens" in capsys.readouterr().err
    assert not list(tmp_path.iterdir())


def test_incomplete_download_never_enters_cache(tmp_path, monkeypatch):
    def response(*args):
        body = io.BytesIO(b"short")
        body.headers = {"Content-Length": "10"}
        return body

    monkeypatch.setattr(stage, "_open_url", response)
    with pytest.raises(OSError, match="Incomplete download"):
        stage._download("https://example.org/index", tmp_path / "index")
    assert not list(tmp_path.iterdir())


def test_short_zstd_response_fails_even_after_a_complete_json_row():
    from http.client import HTTPResponse
    from zstandard import ZstdCompressor

    body = ZstdCompressor().compress(b'{"text":"one"}\n')
    header = f"HTTP/1.1 200 OK\r\nContent-Length: {len(body)}\r\n\r\n".encode()

    def rows(payload):
        stream = io.BytesIO(header + payload)
        response = HTTPResponse(SimpleNamespace(makefile=lambda *args: stream))
        response.begin()
        return list(stage._jsonl(response, "data.zst", "text"))

    assert rows(body) == ["one"]
    with pytest.raises(OSError, match="Incomplete zstd"):
        rows(body[:-1])
