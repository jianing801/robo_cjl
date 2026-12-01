"""Regression checks for the checked-in, independently rescored 50-design panel."""

import json
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
CONFIG = HERE / "configs"
REFERENCE = ROOT / "docs" / "reference"


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def test_initial_50_price_four_snapshot_reproduces_current_default():
    panel = read(REFERENCE / "bo_initial50_price_four_20261201" / "initial_scores.json")
    old_reference = read(REFERENCE / "rpo_original_round5_ppo200" / "normalization.json")
    weights = read(CONFIG / "bo_metric_weights_four.json")
    prices = read(CONFIG / "bo_motor_prices_cny.json")
    assert panel["metric_weights"] == weights
    assert panel["task_weights"] == {"stairs": .4, "backpack": .3, "run": .3}
    assert panel["source"]["conditions_sha256"] == old_reference["conditions_sha256"]
    for task, metrics in panel["original_rpo_baselines"].items():
        assert set(metrics) == set(weights[task])
        assert metrics["motor_total_price_cny"] == 5900
        for metric, baseline in metrics.items():
            if metric != "motor_total_price_cny":
                assert baseline == old_reference["metrics"][task][metric]["baseline"]
        assert sum(weights[task].values()) == pytest.approx(1)
    rows = panel["rows"]
    assert [r["design_number"] for r in rows] == list(range(1, 51))
    assert len({tuple(r["structure_key"]) for r in rows}) == 50
    assert panel["source"]["ppo_updates"] == 200
    assert panel["source"]["measurement_dt_s"] == .005
    feasible = []
    for r in rows:
        _, _, knee, ankle = r["structure_key"]
        price = 2 * prices["knee"][knee] + 4 * prices["ankle"][ankle]
        assert price == r["motor_total_price_cny"]
        if not r["joint_success"]:
            assert r["objective"] is None and r["rank"] is None
            continue
        for task, norm in r["normalized"].items():
            assert set(norm) == set(weights[task])
            assert norm["motor_total_price_cny"] == pytest.approx(price / 5900)
            assert r["task_objectives"][task] == pytest.approx(
                sum(norm[m] * weights[task][m] for m in norm), rel=0, abs=1e-12
            )
        assert r["objective"] == pytest.approx(
            sum(r["task_objectives"][t] * w for t, w in panel["task_weights"].items()),
            rel=0, abs=1e-12
        )
        feasible.append(r)
    assert len(feasible) == panel["successful"] == 49
    assert sum(r["objective"] < 1 for r in feasible) == panel["better_than_original"] == 48
    ranked = sorted(feasible, key=lambda r: r["objective"])
    assert [r["rank"] for r in ranked] == list(range(1, 50))
    assert ranked[0]["design_number"] == 44
    assert ranked[0]["objective"] == pytest.approx(.7779604952390794)
