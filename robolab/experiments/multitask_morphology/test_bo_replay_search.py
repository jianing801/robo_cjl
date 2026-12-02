import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
import bo_replay_search as replay


def library():
    candidates = []
    for i, cost in enumerate([1.2, None, 0.7, 0.5, 0.8, 0.6]):
        key = [round(0.22 + 0.02 * i, 10), 0.3, 'DM-J10010L-2EC', 'DM-J4340P-2EC']
        obs = dict(feasible=cost is not None, objective=cost, motor_total_price_cny=5900)
        candidates.append(dict(design_id=f'tr_{i}', structure_key=key,
                               mean_objective=cost, observations=[obs]))
    return candidates


class Spy:
    fits = []

    def __init__(self, schema, scoring, *, physical, seed):
        self.physical = physical

    def fit(self, observations):
        self.fits.append((self.physical, [o['params']['thigh_m'] for o in observations]))

    def encode(self, params):
        return np.array([[p['thigh_m']] for p in params])

    def ranked_acquisition(self, X):
        return -X[:, 0], 'test_first_hidden'


def test_matched_starts_failures_censoring_and_no_hidden_fit(monkeypatch):
    monkeypatch.setattr(replay, 'PriceAwareSurrogate', Spy)
    Spy.fits.clear()
    candidates = library()
    data = replay.run_replay(candidates, {}, seeds=[2, 3, 5], initial_size=1, budget=2)
    for run in data['runs']:
        first, second = run['methods'].values()
        assert first == second
        steps = first['curve']
        ids = run['initial_numbers'][:]
        for step in steps:
            if step['added']:
                assert step['number'] not in ids
                ids.append(step['number'])
            seen = [candidates[n - 1]['mean_objective'] for n in ids]
            assert step['failed_count'] == seen.count(None)
            assert step['best_cost'] == min((x for x in seen if x is not None), default=None)
        hit = next((s['added'] for s in steps if s['best_cost'] == 0.5), None)
        assert first['queries_to_library_best'] == hit
        assert first['censored'] == (hit is None)
    expected_fits = []
    for run in data['runs']:
        for method, result in run['methods'].items():
            seen = run['initial_numbers'][:]
            for step in result['curve'][1:]:
                expected_fits.append((method == 'physical-matern',
                                      [candidates[i - 1]['structure_key'][0] for i in seen]))
                seen.append(step['number'])
    assert Spy.fits == expected_fits


def test_input_identity_rejects_modified_scoring_and_duplicate(tmp_path):
    scoring = tmp_path/'scoring.json'
    panel = tmp_path/'initial.json'
    scoring.write_text('{}')
    digest = hashlib.sha256(scoring.read_bytes()).hexdigest()
    panel.write_text(json.dumps(dict(scoring_sha256=digest, candidates=library())))
    rows, _, identity = replay.read_library(panel, scoring)
    assert len(rows) == 6 and identity['scoring_sha256'] == digest
    scoring.write_text('{ }')
    with pytest.raises(ValueError, match='scoring'):
        replay.read_library(panel, scoring)
    rows[1]['structure_key'] = rows[0]['structure_key']
    with pytest.raises(ValueError, match='already evaluated'):
        replay.run_replay(rows, {}, seeds=[2], initial_size=1, budget=2)


def test_all_failures_and_oversized_budget():
    rows = library()
    with pytest.raises(ValueError, match='budget'):
        replay.run_replay(rows, {}, seeds=[2], initial_size=1, budget=len(rows))
    with pytest.raises(ValueError, match='feasible'):
        replay.run_replay([rows[1]], {}, seeds=[2], initial_size=1, budget=0)


def test_cli_writes_reproducible_csv_and_json_from_paired_gp(tmp_path):
    prices = json.loads((replay.HERE/'configs'/'bo_motor_prices_cny.json').read_bytes())
    weights = dict(stairs=.4, backpack=.3, run=.3)
    scoring = tmp_path/'scoring.json'
    scoring.write_text(json.dumps(dict(motor_prices_cny=prices, task_weights=weights,
        metrics={task: {'motor_total_price_cny': dict(weight=.1, baseline=5900)} for task in weights})))
    digest = hashlib.sha256(scoring.read_bytes()).hexdigest()
    panel = tmp_path/'initial_observations.json'
    panel.write_text(json.dumps(dict(scoring_sha256=digest, candidates=library())))
    args = ['--panel', str(panel), '--scoring', str(scoring), '--seeds', '1',
            '--initial-size', '2', '--budget', '2', '--output']
    for name in ('first', 'second'):
        replay.main([*args, str(tmp_path/name)])
    for name in ('replay.json', 'curves.csv'):
        assert (tmp_path/'first'/name).read_bytes() == (tmp_path/'second'/name).read_bytes()
    assert len((tmp_path/'first'/'curves.csv').read_text().splitlines()) == 7
    for trace in json.loads((tmp_path/'first'/'replay.json').read_bytes())['runs'][0]['methods'].values():
        assert len(trace['curve']) == 3
