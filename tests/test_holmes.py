"""Exercise the example without fetching the book or allocating a full model."""

import hashlib
import json
from dataclasses import replace

import pytest
import torch

from marin_moe.config import GrugMoeConfig
from scripts import holmes

BOOK = b"""Contents
XII. The Adventure of the Copper Beeches

ADVENTURE I. A SCANDAL IN BOHEMIA

A training paragraph.

"Yes."

XII. THE ADVENTURE OF THE COPPER BEECHES

"Yes."

An unseen paragraph.

End of the Project Gutenberg EBook
""".replace(b"\n", b"\r\n")


def test_holdout_precedes_packing_and_cache_is_verified(tmp_path, monkeypatch):
    path = tmp_path / "1661.txt"
    path.write_bytes(BOOK)
    monkeypatch.setattr(holmes, "SHA256", hashlib.sha256(BOOK).hexdigest())
    train, held_out = holmes.stories(path)
    assert train == [b"ADVENTURE I. A SCANDAL IN BOHEMIA", b"A training paragraph."]
    assert held_out == [
        b"XII. THE ADVENTURE OF THE COPPER BEECHES",
        b'"Yes."',
        b"An unseen paragraph.",
    ]
    path.write_bytes(BOOK[:-1])
    with pytest.raises(ValueError, match="Unexpected book"):
        holmes.stories(path)


def test_holmes_resume_and_eval(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setenv("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    config = replace(GrugMoeConfig.smoke(), vocab_size=259, steps=4)
    monkeypatch.setattr(holmes, "CONFIG", config)
    monkeypatch.setattr(holmes, "SHA256", hashlib.sha256(BOOK).hexdigest())
    (tmp_path / "marin-data").mkdir()
    (tmp_path / "marin-data" / "1661.txt").write_bytes(BOOK)

    def run(*args):
        monkeypatch.setattr("sys.argv", ["holmes.py", *args])
        holmes.main()
        return [json.loads(line) for line in capsys.readouterr().out.splitlines()]

    mode = torch.get_deterministic_debug_mode()
    try:
        full = run("--checkpoint-dir", "control")
        first = run("--until", "2")
        rest = run("--resume", "checkpoints/holmes/step_2")
        assert first[:-1] + rest == full
        assert full[-1]["validation"] == "copper_beeches"
        assert full[-1]["tokens"] == sum(
            len(p) + 1 for p in holmes.stories(tmp_path / "marin-data" / "1661.txt")[1]
        )
        assert run("--eval", "checkpoints/holmes/step_4") == [full[-1]]
    finally:
        torch.set_deterministic_debug_mode(mode)
