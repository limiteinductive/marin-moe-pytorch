"""Evaluate saved weights without constructing an optimizer or a training stream."""

import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from marin_moe import checkpoint, eval, train
from marin_moe.config import GrugMoeConfig
from marin_moe.data import LocalDocuments, PackedDocumentStream, evaluation_batches
from marin_moe.model import GrugMoeModel

from .bitwise import assert_bitwise


def test_checkpoint_evaluation_needs_only_weights_and_eval_files(
    tmp_path, monkeypatch, capsys
):
    def source(name):
        data = tmp_path / f"{name}.npy"
        offsets = tmp_path / f"{name}_offsets.npy"
        np.save(data, np.array([3, 7, 8, 5, 6, 9] * 4, dtype="<i4"))
        np.save(offsets, np.arange(0, 25, 6))
        return dict(path=str(data), offsets=str(offsets))

    files = source("training")
    stream = PackedDocumentStream(
        {"tiny": LocalDocuments(**files)}, global_bs=1, seq_len=12, bos_id=1, eos_id=2
    )
    trainer = train.Trainer(GrugMoeConfig.smoke(), stream, seed=7)
    trainer.train_step()
    path = tmp_path / "checkpoint"
    trainer.save(path)
    data = {"paloma": {"a": source("a")}, "uncheatable": {"b": source("b")}}
    manifest = tmp_path / "eval.json"
    manifest.write_text(json.dumps(data))
    flags = ["--eval-manifest", str(manifest), "--marin-eval-compat"]
    args = SimpleNamespace(
        eval_manifest=manifest,
        marin_eval_compat=True,
        eval_local_batch=8,
        levanter_eval_manifest=None,
    )
    eval.report_validation(
        trainer.model, eval.load_validation(args, trainer.config), bos_id=1, eos_id=2
    )
    expected = capsys.readouterr().out
    assert len(expected.splitlines()) == 4
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr("sys.argv", ["eval", "--checkpoint", str(path), *flags])
    original_load = checkpoint.dcp.load

    def check_keys(state, **kwargs):
        assert all(key == "runtime" or key.startswith("model:") for key in state)
        return original_load(state, **kwargs)

    monkeypatch.setattr(checkpoint.dcp, "load", check_keys)
    for f in files.values():
        Path(f).unlink()
    eval.main()
    assert capsys.readouterr().out == expected
    model, runtime = checkpoint.load_model(path)
    assert runtime["step"] == 1 and not model.training
    assert_bitwise(model.state_dict(), trainer.model.state_dict())


def test_standalone_eval_rejects_missing_inputs(monkeypatch):
    monkeypatch.setattr("sys.argv", ["eval", "--checkpoint", "unused"])
    with pytest.raises(SystemExit, match="2"):
        eval.main()


def test_checkpoint_remembers_determinism(tmp_path, monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setenv("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    args = ["train", "--smoke", "--checkpoint-dir", str(tmp_path), "--until", "1"]
    monkeypatch.setattr("sys.argv", args + ["--deterministic"])
    mode = torch.get_deterministic_debug_mode()
    try:
        torch.use_deterministic_algorithms(False)
        train.main()
        assert not torch.are_deterministic_algorithms_enabled()
        path = tmp_path / "smoke_s42" / "step_1"
        with checkpoint.open_checkpoint(path):
            assert torch.are_deterministic_algorithms_enabled()
        assert not torch.are_deterministic_algorithms_enabled()
        monkeypatch.setattr("sys.argv", args + ["--resume", str(path)])
        with pytest.raises(ValueError, match="deterministic"):
            train.main()
    finally:
        torch.set_deterministic_debug_mode(mode)


def test_nonfinite_domain_loss_fails_and_restores_training_mode():
    model = GrugMoeModel(GrugMoeConfig.smoke(), seed=7)
    model.output_proj.detach()[0, 0] = float("nan")
    batches = evaluation_batches([[3, 4]], seq_len=12, batch_size=1, bos_id=1, eos_id=2)
    with pytest.raises(FloatingPointError, match="tiny"):
        eval.evaluate(model, {"tiny": batches})
    assert model.training
