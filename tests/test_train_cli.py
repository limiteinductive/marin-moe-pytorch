import json
import runpy
from pathlib import Path

import pytest
import torch

from marin_moe.config import GrugMoeConfig
from marin_moe.data import PackedDocumentStream
from marin_moe.train import Trainer, main

from .bitwise import assert_training_state


def test_tiny_and_trainer_end_in_the_same_bitwise_state():
    tiny = runpy.run_path(str(Path(__file__).parents[1] / "tiny.py"))
    config = GrugMoeConfig.smoke()
    stream = PackedDocumentStream(
        {"synthetic": tiny["documents"]},
        seq_len=config.seq_len,
        bos_id=1,
        eos_id=2,
        seed=42,
    )
    trainer = Trainer(config, stream, seed=42)
    list(trainer.run())
    assert_training_state(tiny["model"], tiny["optimizer"], trainer)
    assert tiny["stream"].state_dict() == trainer.stream.state_dict()


def test_smoke_cli_can_stop_and_resume(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)

    def run(*args):
        monkeypatch.setattr("sys.argv", ["trainer", "--smoke", *map(str, args)])
        main()
        return [json.loads(line) for line in capsys.readouterr().out.splitlines()]

    complete = run()
    # Reference losses from the original training code on synthetic CPU data.
    assert len(complete) == 10
    assert complete[0]["loss"] == pytest.approx(3.5828979, abs=1e-4)
    assert complete[-1]["loss"] == pytest.approx(2.8865762, abs=1e-4)
    runpy.run_path(str(Path(__file__).parents[1] / "tiny.py"))
    tiny_losses = [
        float(line.split()[-1]) for line in capsys.readouterr().out.splitlines()
    ]
    assert tiny_losses == pytest.approx([row["loss"] for row in complete], abs=1e-6)
    first = run("--until", 4, "--checkpoint-dir", tmp_path)
    checkpoint = tmp_path / "smoke_s42" / "step_4"
    assert not (tmp_path / "r1_marin_s42").exists()
    rest = run("--resume", checkpoint, "--checkpoint-dir", tmp_path)
    assert first + rest == complete
    assert (checkpoint.parent / "step_10" / "complete.json").is_file()


def test_smoke_cannot_be_labeled_as_a_full_run(monkeypatch, capsys):
    monkeypatch.setattr("sys.argv", ["trainer", "--smoke", "--rung", "r2"])
    with pytest.raises(SystemExit) as error:
        main()
    assert error.value.code == 2
    message = capsys.readouterr().err
    assert "--smoke" in message and "--rung" in message


def test_full_cli_requires_manifest(monkeypatch, capsys):
    monkeypatch.setattr("sys.argv", ["trainer", "--rung", "r1"])
    with pytest.raises(SystemExit) as error:
        main()
    assert error.value.code == 2
    assert "--manifest is required" in capsys.readouterr().err


def test_smoke_cli_scores_pretokenized_eval_manifest(tmp_path, monkeypatch, capsys):
    import numpy as np

    suites = {}
    for suite in ("paloma", "uncheatable"):
        token_path = tmp_path / f"{suite}.npy"
        offsets_path = tmp_path / f"{suite}_offsets.npy"
        np.save(token_path, np.asarray([3, 4] * 6, dtype="<i4"))
        np.save(offsets_path, np.arange(0, 13, 2))
        suites[suite] = {
            "tiny": {"path": token_path.name, "offsets": offsets_path.name}
        }
    manifest = tmp_path / "eval.json"
    manifest.write_text(json.dumps(suites))
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(
        "sys.argv",
        [
            "trainer",
            "--smoke",
            "--until",
            "1",
            "--eval-manifest",
            str(manifest),
            "--marin-eval-compat",
        ],
    )
    main()
    reports = [json.loads(line) for line in capsys.readouterr().out.splitlines()]
    assert reports[0]["step"] == 1
    assert {report["validation"] for report in reports[1:]} == {
        "paloma",
        "uncheatable",
        "paloma_marin_compat",
        "uncheatable_marin_compat",
    }


def test_levanter_targets_use_a_distinct_run_and_reject_native_resume(
    tmp_path, monkeypatch, capsys
):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    args = ["trainer", "--smoke", "--until", "1", "--checkpoint-dir", str(tmp_path)]
    monkeypatch.setattr("sys.argv", args + ["--levanter-targets"])
    main()
    report = json.loads(capsys.readouterr().out)
    assert report["scored_tokens_step"] == 11
    checkpoint = tmp_path / "smoke_s42_levanter_targets" / "step_1"
    assert (checkpoint / "complete.json").exists()
    monkeypatch.setattr("sys.argv", args + ["--resume", str(checkpoint)])
    with pytest.raises(ValueError, match="targets changed"):
        main()
