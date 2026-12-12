"""Synthetic receipt/CSV fixtures for report generation. No simulator or training."""
import csv
import json
from pathlib import Path
from statistics import stdev
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
import bo_dual_report as report
import bo
from bo_continuous import summary
from prefix_reference import price_normalization


def put(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value), encoding='utf8')
    return bo.sha(path)


def read_csv(path):
    with path.open(encoding='utf-8-sig', newline='') as stream:
        return list(csv.DictReader(stream))


def evaluation(seed, update, amount, *, key=bo.RPO_REFERENCE_KEY, design='original', failure=False):
    conditions = bo.read_conditions(bo.PHYSICS_CONDITIONS)
    observed = dict(absolute_mechanical_cot=amount, forward_rmse_mps=amount, roll_pitch_rms_rad_s=amount,
                    cot=99., knee_ankle_max_rated_ratio=7.)
    tasks = {t: dict(status='success', dt_s=.005, observed=observed) for t in bo.TASKS}
    if failure:
        tasks['stairs'] = dict(status='failure', reason='fell', observed=None)
    pair = dict(seed=conditions['seeds'][0], replica=0, feasible=not failure, tasks=tasks)
    return dict(training_seed=seed, ppo_updates=update, kind=bo.REPORT_VERSION, domain='simulation',
                candidate=dict(structure_key=list(key), design_ids=dict.fromkeys(bo.TASKS, design)),
                conditions=conditions, conditions_sha256=bo.digest(conditions), ppo_algorithm=bo.CURRENT_PPO_ALGORITHM,
                critic_warmup_updates=0, pairs=[pair])


@pytest.fixture
def baseline(tmp_path):
    seed = report.SEEDS[0]
    ref = tmp_path/f'original_{seed}/eval_200'
    measured = evaluation(seed, 200, 1.)
    put(ref/'bo_evaluation.json', measured)
    identity = dict(training_seed=seed, updates=200, initial_actor_sha256='actor')
    put(ref/'reference_identity.json', identity)
    benchmark = dict(ppo_algorithm=bo.CURRENT_PPO_ALGORITHM)
    put(ref/'normalization.json', price_normalization(bo, ref, measured, measured['conditions'], benchmark))
    return report.reference(tmp_path)


def test_original_reports_all_raw_points_restarts_and_sample_sd(tmp_path, baseline):
    pytest.importorskip('matplotlib')
    (tmp_path/'original_assets').mkdir()
    for i, seed in enumerate(report.SEEDS):
        folder = tmp_path/f'original_{seed}'
        for update in report.MILESTONES:
            if (i, update) == (0, 200):
                continue
            dest = folder/f'eval_{update}'
            measured = evaluation(seed, update, 1.+i, failure=i == 3 and update == 1000)
            digest = put(dest/'bo_evaluation.json', measured)
            put(dest/'comparison.json', dict(training_seed=seed, updates=update, report_sha256=digest,
                reference=baseline['original_rpo_reference'], performance=bo.objective(measured, baseline)))
        (folder/'tuning').mkdir()
        history = [dict(update=u, session_id='a' if u < 303 else 'b',
                        **{k: str(0.1*u+j) for j, k in enumerate(report.REWARDS)}) for u in range(1, 1001)]
        history[0]['run_mean_reward'] = ''
        report.write_csv(folder/'tuning/mean_reward.csv', history)
    report.main(['--mode', 'original', '--root', str(tmp_path)])
    out = tmp_path/'reports/original'
    raw = read_csv(out/'mean_reward.csv')
    assert len(raw) == 4000 and raw[0]['run_mean_reward'] == ''
    assert [i for i, r in enumerate(raw) if r['restart'] == 'True'] == [302, 1302, 2302, 3302]
    costs = read_csv(out/'costs.csv')
    assert len(costs) == 8 and float(costs[0]['combined_cost']) == pytest.approx(1.)
    assert costs[-1]['combined_cost'] == costs[-1]['stairs_cost'] == ''
    assert costs[-1]['stairs_reason'] == 'fell' and float(costs[-1]['run_cost']) == pytest.approx(3.85)
    stats = bo.read(out/'summary.json')['statistics']
    assert stats[-1]['n'] == 3 and stats[-1]['failed'] == 1
    assert stats[-1]['sample_sd'] == pytest.approx(stdev([1., 1.95, 2.9]))
    assert stats[-1]['mean'] == pytest.approx(1.95)
    assert all((out/name).stat().st_size > 10000 for name in ('costs.png', 'mean_reward.png'))
    changed = tmp_path/f'original_{seed}/eval_1000/comparison.json'
    put(changed, dict(bo.read(changed), training_seed=123))
    with pytest.raises(ValueError, match='Control comparison'):
        report.main(['--mode', 'original', '--root', str(tmp_path)])


def test_missing_reward_rows_or_tampered_baseline_rejected(tmp_path, baseline):
    csv_path = tmp_path/'partial.csv'
    report.write_csv(csv_path, [dict(update=1)])
    with pytest.raises(ValueError, match='Incomplete reward'):
        list(report.reward_rows(csv_path, 0))
    path = tmp_path/f'original_{report.SEEDS[0]}/eval_200/normalization.json'
    put(path, dict(bo.read(path), baseline_score=0))
    with pytest.raises(ValueError, match='normalization'):
        report.reference(tmp_path)


def test_complete_search_preserves_failures_and_independently_checks_order(tmp_path, baseline):
    pytest.importorskip('matplotlib')
    panel, search = tmp_path/'panel', tmp_path/'search'
    keys = bo.calibration_keys()
    benchmark = dict(baseline['benchmark'], source_plan_sha256='shared', reports=[])
    keys += [(round(.20001+i*.001, 10), .3, *bo.RPO_REFERENCE_KEY[2:]) for i in range(50)]
    initial, history, rows = [], [], []
    for n, key in enumerate(keys, 1):
        design = f'id{n}'
        measured = evaluation(report.SEEDS[0], 200, .5 if n == 32 else 1., key=key,
                              design=design, failure=n in (3, 62))
        folder = panel/f'design_{n:02d}' if n <= 50 else search/f'trial_{n-1:04d}/candidate'
        manifest = dict(source_plan_sha256='shared', updates=200, initial_actor_sha256='actor',
                        candidate=measured['candidate'], conditions_sha256=measured['conditions_sha256'],
                        native_ppo_settings=bo.CURRENT_PPO_SETTINGS, ppo_algorithm=bo.CURRENT_PPO_ALGORITHM)
        measured['evaluation_manifest_sha256'] = put(folder/'manifest.json', manifest)
        path = folder/'bo_evaluation.json'
        digest = put(path, measured)
        row = dict(design_id=design, structure_key=list(key), evaluation=str(path), **bo.objective(measured, baseline))
        if n <= 50:
            rel = path.relative_to(panel).as_posix()
            benchmark['reports'].append(dict(report=rel, sha256=digest))
            initial.append(dict(row, report=rel))
            history.append(dict(design_id=design, structure_key=list(key), report=str(path), report_sha256=digest))
        else:
            proposal = dict(kind='continuous_bo_proposal_v1', trial_number=n, structure_key=list(key))
            put(folder.parent/'proposal.json', proposal)
            put(folder.parent/'observation.json', dict(row, **proposal))
        rows.append(summary(row))
    put(panel/'manifest.json', {})
    put(panel/'measurements_completed.json', dict(reports=benchmark['reports']))
    scoring = dict(baseline, measurement_panel=bo.measurement_panel_source(panel), benchmark=benchmark)
    dest = tmp_path/'scoring'
    frozen = put(dest/'scoring.json', scoring)
    observations = put(dest/'initial_observations.json', dict(scoring_sha256=frozen, candidates=initial))
    put(dest/'completed.json', dict(scoring_sha256=frozen, initial_observations_sha256=observations))
    sha = put(search/'verified_history_0050.json', dict(scoring_sha256=frozen, records=history))
    schema = dict(ranges_m=dict(thigh=[.2, .4], calf=[.25, .45]),
                  knees=[bo.RPO_REFERENCE_KEY[2]], ankles=[bo.RPO_REFERENCE_KEY[3]])
    protocol = dict(benchmark, scoring_sha256=frozen, seed=42, conditions_sha256=scoring['conditions_sha256'])
    put(search/'manifest.json', dict(kind='rpo_shared_continuous_bo_search_v2', historical_trials=50,
        history_sha256=sha, original_protocol=protocol, total_trials=100, search_schema=schema, allowed_ankles=schema['ankles']))
    put(search/'budget_0100.json', dict(trials=100, best_observed=rows[31], candidates=rows))
    report.main(['--root', str(tmp_path), '--mode', 'search'])
    out = tmp_path/'reports/search'
    ranking = read_csv(out/'ranking.csv')
    assert len(ranking) == 100 and ranking[0]['trial'] == '32'
    assert [r['trial'] for r in ranking if r['rank'] == r['combined_cost'] == ''] == ['3', '62']
    assert (out/'search.png').stat().st_size > 10000
    assert bo.read(out/'summary.json')['failed_trials'] == [3, 62]
    put(search/'budget_0100.json', dict(trials=100, best_observed=rows[0], candidates=rows))
    with pytest.raises(ValueError, match='winner'):
        report.main(['--root', str(tmp_path), '--mode', 'search'])
