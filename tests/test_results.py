"""Check archived losses against the domain values and training presets."""

import csv
import json
import math
from pathlib import Path
from statistics import mean

import pytest

from marin_moe.config import GrugMoeConfig, OptimizerConfig


@pytest.mark.parametrize("rung", [1, 2])
def test_run_record(rung):
    runs = json.loads((Path(__file__).parents[1] / "results.json").read_text())
    run = runs[f"r{rung}"]
    config = GrugMoeConfig.rung(rung)
    assert (run["seed"], run["steps"], run["tokens"]) == (
        42,
        config.steps,
        config.tokens,
    )
    for suite, count in (("paloma", 16), ("uncheatable", 7)):
        native = run["evals"][suite]
        compat = run["evals"][suite + "_marin_compat"]
        assert native["domains"].keys() == compat["domains"].keys()
        for report in (native, compat):
            assert len(report["domains"]) == count
            assert report["macro"] == pytest.approx(mean(report["domains"].values()))


def test_training_traces_match_the_recipe():
    config = {f"r{i}": GrugMoeConfig.rung(i) for i in (1, 2)}
    losses = {name: [] for name in config}
    schedule = OptimizerConfig()
    with (Path(__file__).parents[1] / "training-traces.csv").open() as f:
        for row in csv.DictReader(f):
            rung = row["rung"]
            cfg = config[rung]
            step = int(row["step"])
            assert step == len(losses[rung]) + 1
            assert 0 < int(row["scored_tokens_step"]) <= cfg.tpb
            assert float(row["lr_multiplier"]) == schedule.multiplier(step / cfg.steps)
            loss = float(row["loss"])
            assert math.isfinite(loss) and loss >= 0
            losses[rung].append(loss)
    for name, cfg in config.items():
        assert len(losses[name]) == cfg.steps
    # Independently recorded means from the original run summaries.
    assert mean(losses["r1"][-100:]) == pytest.approx(3.220813715457916)
    assert mean(losses["r2"][-100:]) == pytest.approx(2.9103765058517457)
