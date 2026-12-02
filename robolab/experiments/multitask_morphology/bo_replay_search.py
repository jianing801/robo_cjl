"""Paired CPU replay on a finite library of measured three-task structures."""
import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[2]))
from bo_continuous import checked_key, parameters
from rough_bo.physical_price_gp import PriceAwareSurrogate


def read_library(panel_path, scoring_path):
    """Bind the measurements to the exact scoring bytes used to produce them."""
    panel_bytes = panel_path.read_bytes()
    scoring_bytes = scoring_path.read_bytes()
    identity = dict(panel_sha256=hashlib.sha256(panel_bytes).hexdigest(),
                    scoring_sha256=hashlib.sha256(scoring_bytes).hexdigest())
    panel = json.loads(panel_bytes)
    if panel['scoring_sha256'] != identity['scoring_sha256']:
        raise ValueError('The scoring hash differs from the measured panel')
    receipt = scoring_path.with_name('completed.json')
    if receipt.exists():
        completed = json.loads(receipt.read_bytes())
        if (completed.get('scoring_sha256') != identity['scoring_sha256'] or
                completed.get('initial_observations_sha256') != identity['panel_sha256']):
            raise ValueError('The panel and scoring do not match the completion receipt')
    return panel['candidates'], json.loads(scoring_bytes), identity


def training_schema():
    grid = json.loads((HERE/'configs'/'rough.json').read_bytes())['grid']
    return dict(knees=grid['knee_pool'], ankles=grid['ankle_pool'],
                ranges_m={leg: grid[leg + '_range_m'] for leg in ('thigh', 'calf')})


def measured_rows(candidates, schema):
    params, observations, seen, designs = [], [], set(), set()
    for row in candidates:
        key = checked_key(row['structure_key'], schema, seen)
        if row['design_id'] in designs:
            raise ValueError('Duplicate design ID in replay panel')
        seen.add(key)
        designs.add(row['design_id'])
        # Current BO measures one fixed seed per structure. Reject incomplete rows.
        if len(row['observations']) != 1:
            raise ValueError('Replay requires one measured observation per structure')
        obs = row['observations'][0]
        cost = obs['objective']
        if (type(obs['feasible']) is not bool or
                (obs['feasible'] and (type(cost) not in (int, float) or not math.isfinite(cost))) or
                (not obs['feasible'] and cost is not None) or row['mean_objective'] != cost):
            raise ValueError('Inconsistent feasibility or objective in replay panel')
        params.append(parameters(key))
        observations.append(dict(obs, params=params[-1]))
    return params, observations


def replay_method(model, params, observations, initial, budget):
    """Only rows accepted before the current step are passed to the surrogate."""
    seen = list(initial)
    available = [index for index in range(len(params)) if index not in seen]
    observed = [observations[index] for index in seen]
    best = min((o['objective'] for o in observed if o['feasible']), default=None)
    failures = sum(not o['feasible'] for o in observed)
    curve = [dict(added=0, number=None, feasible=None, observed_cost=None,
                  best_cost=best, failed_count=failures)]
    for step in range(1, budget + 1):
        model.fit(observed.copy())
        pool = model.encode([params[index] for index in available])
        values, _ = model.ranked_acquisition(pool)
        picked = available.pop(int(np.argmax(values)))
        obs = observations[picked]
        observed.append(obs)
        cost = obs['objective']
        if obs['feasible']:
            best = cost if best is None else min(best, cost)
        else:
            failures += 1
        curve.append(dict(added=step, number=picked + 1, feasible=obs['feasible'],
                          observed_cost=cost, best_cost=best, failed_count=failures))
    return curve


def run_replay(candidates, scoring, *, seeds, initial_size, budget):
    if initial_size < 1 or budget < 0 or initial_size + budget > len(candidates):
        raise ValueError('Initial size and added budget must fit in the finite panel')
    seeds = list(seeds)
    if not seeds or min(seeds) < 0 or len(set(seeds)) != len(seeds):
        raise ValueError('Replay needs distinct nonnegative seeds')
    schema = training_schema()
    params, obs = measured_rows(candidates, schema)
    costs = [o['objective'] for o in obs if o['feasible']]
    if not costs:
        raise ValueError('The finite library has no measured feasible structure')
    # This oracle is only used to grade finished traces, never to select a candidate.
    optimum = min(costs)
    methods = {'categorical-price': False, 'physical-matern': True}
    runs = []
    for seed in seeds:
        initial = np.random.default_rng(seed).choice(len(params), size=initial_size, replace=False).tolist()
        results = {}
        for name, physical in methods.items():
            model = PriceAwareSurrogate(schema, scoring, seed=seed, physical=physical)
            curve = replay_method(model, params, obs, initial, budget)
            hit = next((s['added'] for s in curve if s['best_cost'] == optimum), None)
            results[name] = dict(curve=curve, queries_to_library_best=hit, censored=hit is None)
        runs.append(dict(seed=seed, initial_numbers=[i + 1 for i in initial], methods=results))
    summary = {}
    for name in methods:
        hits = [r['methods'][name]['queries_to_library_best'] for r in runs]
        summary[name] = dict(best_in_start=hits.count(0),
                             found_after_start=sum(v is not None and v > 0 for v in hits),
                             censored_at_budget=hits.count(None))
    return dict(library_size=len(candidates), structures=[
        dict(number=i + 1, design_id=row['design_id'], structure_key=row['structure_key'])
        for i, row in enumerate(candidates)], schema=schema, initial_size=initial_size, budget=budget,
        library_best_cost=optimum, library_best_numbers=[
            i + 1 for i, o in enumerate(obs) if o['objective'] == optimum],
        runs=runs, summary=summary)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--panel', required=True, type=Path, help='Frozen initial_observations.json')
    parser.add_argument('--scoring', required=True, type=Path, help='Matching frozen scoring.json')
    parser.add_argument('--output', required=True, type=Path, help='New directory for replay.json and curves.csv')
    parser.add_argument('--seeds', type=int, default=20, help='Number of paired starts, numbered from seed 0')
    parser.add_argument('--initial-size', type=int, default=12)
    parser.add_argument('--budget', type=int, default=8, help='Additional queries after the shared start')
    args = parser.parse_args(argv)
    if args.output.exists():
        parser.error('Use a new output directory')
    candidates, scoring, identity = read_library(args.panel, args.scoring)
    result = run_replay(candidates, scoring, seeds=range(args.seeds),
                        initial_size=args.initial_size, budget=args.budget)
    result.update(identity)
    args.output.mkdir(parents=True, exist_ok=False)
    (args.output/'replay.json').write_text(json.dumps(result, indent=2, allow_nan=False), encoding='utf-8')
    with (args.output/'curves.csv').open('w', newline='', encoding='utf-8') as output:
        writer = csv.DictWriter(output, fieldnames=['seed', 'method', 'added', 'number', 'feasible',
                                                    'observed_cost', 'best_cost', 'failed_count'])
        writer.writeheader()
        for run in result['runs']:
            for method, trace in run['methods'].items():
                writer.writerows(dict(seed=run['seed'], method=method, **step) for step in trace['curve'])
    print(json.dumps(result['summary'], ensure_ascii=False))


if __name__ == '__main__':
    main()
