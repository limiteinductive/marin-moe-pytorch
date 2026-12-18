import math
import random
from copy import deepcopy
from dataclasses import replace

import numpy as np
import pytest
import torch
from torch.testing import assert_close

from marin_moe.config import GrugMoeConfig, OptimizerConfig
from marin_moe.data import BatchPrefetch, PackedDocumentStream, evaluation_batches
from marin_moe.eval import evaluate, evaluate_suites
from marin_moe.model import GrugMoeModel
from marin_moe.train import Trainer

from .bitwise import assert_bitwise, assert_training_state


def make_stream(bs, *, levanter_targets=False):
    return PackedDocumentStream(
        {"tiny": [[3, 4, 5 + i % 12, 4, 6] for i in range(24)]},
        seq_len=12,
        bos_id=1,
        eos_id=2,
        global_bs=bs,
        levanter_targets=levanter_targets,
        seed=42,
        stream_tag="branch_a",
    )


def test_bitwise_check_rejects_signed_zero_and_one_ulp():
    for x, y in [(0.0, -0.0), (1.0, 1.0 + torch.finfo(torch.float32).eps)]:
        with pytest.raises(AssertionError, match="state.weight"):
            assert_bitwise({"weight": torch.tensor(x)}, {"weight": torch.tensor(y)})


def test_splitting_a_batch_preserves_gradients_and_router_biases():
    config = replace(GrugMoeConfig.smoke(bs=2), L=2)

    def stream():
        return PackedDocumentStream(
            {"tiny": [[3, 4], list(range(5, 15))] * 6},
            seq_len=config.seq_len,
            bos_id=1,
            eos_id=2,
            global_bs=2,
            seed=42,
            stream_tag="branch_a",
        )

    # A mean of the two per-row losses would give the short documents too much weight.
    assert (stream().batch(2).target_ids != -100).sum(dim=1).tolist() == [9, 11]
    full = Trainer(config, stream(), seed=42)
    split = Trainer(config, stream(), seed=42, micro_batch_size=1)
    expected, actual = full.train_step(), split.train_step()
    assert expected["scored_tokens_step"] == actual["scored_tokens_step"] == 20
    assert actual["loss"] == pytest.approx(expected["loss"])
    for a, b in zip(full.model.parameters(), split.model.parameters(), strict=True):
        assert_close(a.grad, b.grad, atol=1e-6, rtol=1e-5)

    # The next batch must see a single calibration using both rows in every layer.
    for a, b in zip(full.model.layers, split.model.layers, strict=True):
        assert int(a.router.steps) == int(b.router.steps) == 1
        assert_close(a.router.router_bias, b.router.router_bias, atol=1e-6, rtol=1e-5)
    assert split.train_step()["loss"] == pytest.approx(
        full.train_step()["loss"], abs=1e-5
    )


def test_empty_global_batch_cannot_advance_the_optimizer(monkeypatch):
    trainer = Trainer(GrugMoeConfig.smoke(), make_stream(1))
    batch = trainer.stream.batch(1)
    batch.target_ids.fill_(-100)
    monkeypatch.setattr(trainer.stream, "batch", lambda size: batch)
    with pytest.raises(ValueError, match="No scored tokens"):
        trainer.train_step()
    assert trainer.step == 0
    assert not trainer.optimizer.state
    assert trainer.model.layers[0].router.steps.item() == 0


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("levanter_targets", [False, True])
def test_microbatch_resume_is_bitwise_exact(tmp_path, dtype, levanter_targets):
    config = GrugMoeConfig.smoke(bs=2, backend="auto")

    def make_trainer(**kwargs):
        return Trainer(
            config,
            make_stream(config.bs, levanter_targets=levanter_targets),
            seed=42,
            micro_batch_size=1,
            storage_dtype=dtype,
            **kwargs,
        )

    uninterrupted = make_trainer()
    expected = list(uninterrupted.run())
    interrupted = make_trainer(checkpoint_dir=tmp_path)
    assert_bitwise(list(interrupted.run(until=8)), expected[:8])
    assert int(interrupted.model.layers[0].router.steps) == 8
    if dtype == torch.bfloat16:
        assert any(
            "master_param" in state for state in interrupted.optimizer.state.values()
        )
    path = interrupted.checkpoint_dir / "branch_80"

    state = interrupted.stream.state_dict()
    resumed = make_trainer(checkpoint_dir=tmp_path)
    resumed.resume(path)
    assert resumed.stream.state_dict() == state
    assert_bitwise(list(resumed.run()), expected[8:])
    assert resumed.stream.state_dict() == uninterrupted.stream.state_dict()
    assert_training_state(resumed.model, resumed.optimizer, uninterrupted)
    assert expected[7]["lr_multiplier"] == pytest.approx(0.202020202)
    assert expected[-1]["lr_multiplier"] == 0.0


def test_checkpoint_recovers_after_interrupted_write(tmp_path, monkeypatch):
    import marin_moe.checkpoint as checkpoint

    trainer = Trainer(GrugMoeConfig.smoke(), make_stream(1), seed=42)
    trainer.train_step()
    path = tmp_path / "step_1"
    trainer.prefetch = BatchPrefetch(trainer.stream, trainer.local_bs)
    trainer.prefetch.next()
    consumed = trainer.prefetch.consumed

    def interrupted_save(*args, checkpoint_id, **kwargs):
        checkpoint_id.mkdir()
        (checkpoint_id / "partial").touch()
        raise OSError("interrupted write")

    with monkeypatch.context() as mock:
        mock.setattr(checkpoint.dcp, "save", interrupted_save)
        with pytest.raises(OSError, match="interrupted"):
            trainer.save(path)
    assert trainer.stream.state_dict() == consumed
    assert not path.exists()
    with pytest.raises(FileNotFoundError, match="No checkpoint"):
        trainer.resume(path)
    path.mkdir()
    with pytest.raises(ValueError, match="Incomplete"):
        trainer.resume(path)

    path.rmdir()
    trainer.save(path)
    expected_rng = (torch.rand(1), random.random(), np.random.rand())
    trainer.resume(path)
    assert_bitwise((torch.rand(1), random.random(), np.random.rand()), expected_rng)
    with pytest.raises(FileExistsError):
        trainer.save(path)


def test_eval_suites_mask_boundaries_and_keep_separate_denominators():
    config = GrugMoeConfig.smoke()
    trainer = Trainer(config, make_stream(1), seed=42)
    model = trainer.model
    with torch.no_grad():
        model.output_proj.zero_()
    state = deepcopy(model.state_dict())

    # Six four-token docs fill two flat windows. Clean evaluation scores
    # three targets per doc. Each compat window counts two virtual spaces.
    reports = dict(
        evaluate_suites(
            model,
            {"paloma": {"domain": [[3, 4]] * 6}},
            seq_len=12,
            batch_size=2,
            bos_id=1,
            eos_id=2,
            marin_eval_compat=True,
        )
    )
    clean = reports["paloma"]
    compat = reports["paloma_marin_compat"]
    assert clean["macro"] == pytest.approx(math.log(config.vocab_size))
    assert clean["domains"]["domain"]["tokens"] == 18
    assert compat["domains"]["domain"]["tokens"] == 26
    assert compat["domains"]["domain"]["scored_tokens"] == 18
    assert compat["macro"] == pytest.approx(clean["macro"] * 18 / 26)
    assert model.training
    assert_bitwise(model.state_dict(), state)


def test_macro_weights_each_domain_equally():
    model = GrugMoeModel(GrugMoeConfig.smoke(), seed=42)
    domains = {
        name: evaluation_batches(docs, seq_len=12, batch_size=1, bos_id=1, eos_id=2)
        for name, docs in {"short": [[3, 4]], "long": [list(range(5, 15))]}.items()
    }
    report = evaluate(model, domains)
    first, second = report["domains"].values()
    assert first["tokens"] != second["tokens"]
    a, b = first["nats_per_token"], second["nats_per_token"]
    assert abs(a - b) > 1e-3
    assert report["macro"] == pytest.approx((a + b) / 2)


def test_restart_requires_latest_checkpoint_or_a_new_run_id(tmp_path):
    def new(run_id="original"):
        return Trainer(
            GrugMoeConfig.smoke(),
            make_stream(1),
            run_id=run_id,
            checkpoint_dir=tmp_path,
            save_every=3,
        )

    original = new()
    list(original.run(until=8))
    # At 80% the latest checkpoint has a special name.
    branch = original.checkpoint_dir / "branch_80"
    fresh = new()
    with pytest.raises(FileNotFoundError, match="branch_80"):
        fresh.resume(branch.parent / "step_8")
    cursor = fresh.stream.state_dict()
    with pytest.raises(FileExistsError, match="branch_80"):
        list(fresh.run(until=2))
    assert fresh.step == 0 and fresh.stream.state_dict() == cursor

    list(original.run())
    stale = new()
    stale.resume(branch)
    with pytest.raises(FileExistsError, match="step_10"):
        list(stale.run())
    assert stale.step == 8

    fork = new("fork")
    fork.resume(branch)
    list(fork.run())
    assert_training_state(fork.model, fork.optimizer, original)
    for run in (original, fork):
        assert (run.checkpoint_dir / "step_10" / "complete.json").is_file()


@pytest.mark.parametrize("bad", [math.nan, math.inf])
@pytest.mark.parametrize("where", ["loss", "gradient", "router"])
def test_nonfinite_step_never_updates_or_saves(tmp_path, bad, where):
    trainer = Trainer(GrugMoeConfig.smoke(), make_stream(1), checkpoint_dir=tmp_path)
    list(trainer.run(until=1))
    model = deepcopy(trainer.model.state_dict())
    optimizer = deepcopy(trainer.optimizer.state_dict())

    def corrupt(module, args, out):
        if where == "router":
            out.router_scores[0] = out.router_scores[0] * bad
        else:
            out.nll = out.nll * bad

    if where != "gradient":
        trainer.model.register_forward_hook(corrupt)
    else:
        trainer.model.output_proj.register_hook(lambda grad: grad * bad)
    with pytest.raises(FloatingPointError, match="step 2"):
        list(trainer.run(until=2))
    assert trainer.step == 1
    assert_bitwise(trainer.model.state_dict(), model)
    assert_bitwise(trainer.optimizer.state_dict(), optimizer)
    assert (trainer.checkpoint_dir / "step_1" / "complete.json").is_file()
    assert not (trainer.checkpoint_dir / "step_2").exists()


def test_optimizer_experiment_cannot_resume_with_the_wrong_schedule(tmp_path):
    config = GrugMoeConfig.smoke()
    schedule = OptimizerConfig(warmup=0.5)
    trainer = Trainer(config, make_stream(1), opt_cfg=schedule)
    assert trainer.train_step()["lr_multiplier"] == pytest.approx(0.2)
    trainer.save(tmp_path / "step_1")
    with pytest.raises(ValueError, match="configuration mismatch"):
        Trainer(config, make_stream(1)).resume(tmp_path / "step_1")
    replay = Trainer(config, make_stream(1), opt_cfg=schedule)
    replay.resume(tmp_path / "step_1")
    assert_bitwise(trainer.train_step(), replay.train_step())
    assert_training_state(trainer.model, trainer.optimizer, replay)


@pytest.mark.parametrize("levanter_targets", [False, True])
def test_eos_embedding_learns_only_when_post_eos_is_scored(levanter_targets):
    stream = PackedDocumentStream(
        {"example": [[3, 4]] * 6},
        seq_len=12,
        bos_id=1,
        eos_id=2,
        global_bs=2,
        levanter_targets=levanter_targets,
    )
    trainer = Trainer(GrugMoeConfig.smoke(bs=2), stream, micro_batch_size=1)
    report = trainer.train_step()
    assert report["scored_tokens_step"] == (22 if levanter_targets else 18)
    eos = trainer.stream.eos_id
    assert trainer.model.output_proj.grad[eos].any()
    assert bool(trainer.model.token_embed.weight.grad[eos].any()) == levanter_targets
