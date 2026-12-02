from pathlib import Path
import hashlib
import json
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
import bo_compare_searches as compare


def test_failed_trial_counts_in_same_order_and_partial_run_is_paired():
    rows = [dict(design_id=str(i), structure_key=[i, 1, "k", "a"],
                 valid_pairs=1, complete_objectives=1, joint_successes=1,
                 mean_objective=1.) for i in range(50)]
    failed = dict(rows[0], design_id="f", structure_key=[51, 1, "k", "a"],
                  mean_objective=None, joint_successes=0, complete_objectives=0)
    won = dict(rows[0], design_id="w", structure_key=[52, 1, "k", "a"], mean_objective=.8)
    out = compare.curve(rows, [failed, won])
    assert [(p["new_trials"], p["best_cost"], p["failed_new_trials"]) for p in out] == [
        (0, 1., 0), (1, 1., 1), (2, .8, 1)]
    assert out[-1]["best_trial"] == 52


def test_unsuccessful_trials_may_not_be_assigned_a_score():
    with pytest.raises(ValueError):
        compare.checked_cost(dict(valid_pairs=1, joint_successes=0, complete_objectives=0,
                                  mean_objective=.1))


def test_protocol_comparison_identifies_warmup_and_motor_pool():
    base = dict(critic_zero_from=56, allowed_ankles=["a", "b"], seed=2)
    new = dict(base, critic_zero_from=51, allowed_ankles=["a"])
    assert set(compare.protocol_differences(base, new)) == {"critic_zero_from", "allowed_ankles"}


def test_initial_history_checks_ids_order_and_report_hashes():
    initial = []
    records = []
    reports = []
    for i in range(50):
        initial.append(dict(design_id=f"d{i}", structure_key=[i, 1, "k", "a"], report=str(i)))
        records.append(dict(design_id=f"d{i}", structure_key=[i, 1, "k", "a"], report_sha256=str(i)))
        reports.append(dict(report=str(i), sha256=str(i)))
    history = dict(scoring_sha256="score", records=records)
    compare.check_prefix(initial, reports, history, "score")
    records[0], records[1] = records[1], records[0]
    with pytest.raises(ValueError):
        compare.check_prefix(initial, reports, history, "score")


def test_completed_budget_and_pending_trial_are_distinct(tmp_path, monkeypatch):
    initial = [dict(design_id=f'd{i}', structure_key=[round(.20+.001*i, 3), .3, 'k', 'a'], report=str(i),
                    valid_pairs=1, joint_successes=1, complete_objectives=1, mean_objective=1.)
               for i in range(50)]
    reports = [dict(report=str(i), sha256=str(i)) for i in range(50)]
    benchmark = dict(reports=reports, updates=200, ppo_algorithm='p', source_plan_sha256='plan',
                     initial_actor_sha256='actor')
    scoring = dict(benchmark=benchmark, conditions_sha256='conditions')
    history = dict(scoring_sha256='score', records=[
        dict(structure_key=r['structure_key'], design_id=r['design_id'], report_sha256=str(i))
        for i,r in enumerate(initial)])
    write = lambda path, data: path.write_text(json.dumps(data), encoding='utf8')
    write(tmp_path/'verified_history_0050.json', history)
    schema = dict(ranges_m=dict(thigh=[.2,.4], calf=[.25,.45]), knees=['k'], ankles=['a'])
    manifest = dict(kind='rpo_shared_continuous_bo_search_v2', historical_trials=50,
                    total_trials=52, history_sha256=compare.bo.sha(tmp_path/'verified_history_0050.json'),
                    original_protocol=dict(benchmark, seed=42, scoring_sha256='score', conditions_sha256='conditions'),
                    search_schema=schema, allowed_ankles=['a'])
    write(tmp_path/'manifest.json', manifest)
    trial = tmp_path/'trial_0050'
    trial.mkdir()
    prop = dict(structure_key=[.35,.3,'k','a'], kind='continuous_bo_proposal_v1', trial_number=51)
    write(trial/'proposal.json', prop)
    read_run = lambda: compare.read_run(tmp_path, scoring, 'score', initial)
    assert read_run()['completed_new'] == 0
    candidate = trial/'candidate'
    candidate.mkdir()
    write(candidate/'manifest.json', {'source_plan_sha256':'test'})
    write(candidate/'bo_evaluation.json', {})
    report = dict(conditions={}, ppo_updates=200, conditions_sha256='conditions',
                  candidate=dict(structure_key=prop['structure_key'],design_ids={'stairs':'new'}))
    measured = dict(valid_pairs=1, joint_successes=0, complete_objectives=0, mean_objective=None)
    monkeypatch.setattr(compare.bo, 'initial_report', lambda *a: report)
    monkeypatch.setattr(compare, 'score_report', lambda *a: measured)
    obs = dict(prop, design_id='new', **measured)
    write(trial/'observation.json', obs)
    result = read_run()
    assert result['completed_new'] == result['failed_new'] == 1
    assert not result['complete']
    write(trial/'observation.json',dict(obs, mean_objective=.1))
    with pytest.raises(ValueError, match='differs from measurement'):
        read_run()
    write(trial/'observation.json',obs)
    write(tmp_path/'budget_0052.json',dict(trials=51,candidates=initial+[obs]))
    with pytest.raises(ValueError, match='Incomplete final budget'):
        read_run()


def test_configured_motor_caps_distinguished_from_actually_narrowed_pool():
    schema = {'knees': ['k', 'q'], 'ankles': ['a', 'b']}
    caps = {'knees': {'k': 1}, 'ankles': {}}
    row = {'structure_key': [.3, .4, 'k', 'a']}
    other = {'structure_key': [.3, .4, 'q', 'a']}
    assert compare.check_motor_caps(schema, caps, [other, row])['completed_trials_with_restricted_pool'] == []
    assert compare.check_motor_caps(schema, caps, [row, other])['completed_trials_with_restricted_pool'] == [52]
    with pytest.raises(ValueError, match='violates'):
        compare.check_motor_caps(schema, caps, [row, row])


def test_archive_budget_cross_checked_against_verified_index(tmp_path):
    import io
    import tarfile

    def dump(path, data):
        path.write_text(json.dumps(data), encoding='utf8')
        return compare.bo.sha(path)

    raw = dict(valid_pairs=1, joint_successes=1, complete_objectives=1, mean_objective=.8,
               design_id='robot', structure_key=[.25,.3,'k','a'])
    data = {'budget_0001.json': dict(trials=1, candidates=[raw]), 'manifest.json': {'tag':'manifest'},
            'verified_history_0050.json': {'tag':'history'}}
    inventory = {}
    with tarfile.open(tmp_path/'metadata.tar.gz', 'w:gz') as archive:
        for name, obj in data.items():
            body = json.dumps(obj).encode()
            path = 'metadata/main/search/' + name
            inventory[path] = dict(sha256=hashlib.sha256(body).hexdigest())
            member = tarfile.TarInfo(path)
            member.size = len(body)
            archive.addfile(member, io.BytesIO(body))
    (tmp_path/'integrity').mkdir()
    dump(tmp_path/'integrity/metadata.json', {'source':{'entries':inventory}})
    index = dict(scoring_sha256='score', structures=[
        dict(number=1, design_id='robot', structure_key=raw['structure_key'], cost=.8, success=True)])
    index_hash = dump(tmp_path/'archive_index.json', index)
    verified = dict(index_sha256=index_hash, scoring_sha256='score', count=1,
                    budget_sha256=inventory['metadata/main/search/budget_0001.json']['sha256'])
    dump(tmp_path/'ARCHIVE_VERIFIED.json', verified)
    _, _, budget = compare.archive_metadata(tmp_path)
    assert budget['candidates'] == [raw]
    index['structures'][0]['cost'] = .5
    verified['index_sha256'] = dump(tmp_path/'archive_index.json', index)
    dump(tmp_path/'ARCHIVE_VERIFIED.json', verified)
    with pytest.raises(ValueError, match='Archived? index|Archive index'):
        compare.archive_metadata(tmp_path)


def test_historical_zero_from_56_against_physical_zero_from_51():
    old = dict(critic_zero_from=56)
    new = dict(critic_zero_from=51)
    assert compare.warmup_difference(old, new, 100) == dict(
        first_trial=51, last_trial=55, baseline_updates=10, improved_updates=0)
    assert compare.warmup_difference(old, new, 53)['last_trial'] == 53
    assert compare.warmup_difference(old, new, 50) is None
    assert compare.warmup_difference(new, new, 100) is None


@pytest.mark.parametrize('baseline_method,baseline_seed,comparison_type,matched', [
    ('categorical-price', 42, 'exact_price_kernel_comparison', True),
    ('categorical-price', 17, 'exact_price_kernel_comparison', False),
    ('legacy', 42, 'historical_legacy_comparison', False),
])
def test_comparison_reports_controlled_conditions(tmp_path, monkeypatch, baseline_method,
                                                 baseline_seed, comparison_type, matched):
    initial = [dict(design_id=f'd{i}', structure_key=[.2+i/1000, .3, 'k', 'a'], report=str(i),
                    valid_pairs=1, joint_successes=1, complete_objectives=1, mean_objective=.9)
               for i in range(50)]
    reports = [dict(report=str(i), sha256=str(i)) for i in range(50)]
    protocol = dict(updates=200, ppo_algorithm='pcgrad', source_plan_sha256='plan',
                    initial_actor_sha256='actor', conditions_sha256='cond', scoring_sha256='score')
    scoring = dict(benchmark=dict(protocol, reports=reports), conditions_sha256='cond')
    monkeypatch.setattr(compare, 'read_scoring', lambda path: (scoring, 'score', initial))
    schema = dict(ranges_m=dict(thigh=[.2,.4], calf=[.25,.45]), knees=['k'], ankles=['a'])
    for name, method, seed in [('base', baseline_method, baseline_seed), ('new', 'physical-matern', 42)]:
        folder = tmp_path/name
        folder.mkdir()
        history_file = folder/'verified_history_0050.json'
        history_file.write_text(json.dumps(dict(scoring_sha256='score', records=[
            dict(design_id=r['design_id'], structure_key=r['structure_key'], report_sha256=str(i))
            for i, r in enumerate(initial)])))
        manifest = dict(kind='rpo_shared_continuous_bo_search_v2', historical_trials=50,
                        total_trials=100, history_sha256=compare.bo.sha(history_file),
                        original_protocol=dict(protocol, seed=seed), search_schema=schema,
                        allowed_ankles=['a'], first_zero_warmup_trial=51, ankle_quota_disabled=True,
                        acquisition='sobol_local_refined_global_incumbent_constrained_EI',
                        coordinator_sha256='same', asset_builder_sha256='assets')
        if method != 'legacy':
            manifest['search_surrogate'] = dict(method=method, version=1,
                                                implementation_sha256='price-model')
        else:
            manifest['first_zero_warmup_trial'] = 56
        (folder/'manifest.json').write_text(json.dumps(manifest))
    result = compare.compare_searches(tmp_path/'base', tmp_path/'new', tmp_path/'scoring.json')
    assert result['comparison_type'] == comparison_type
    assert result['matched_protocol'] is matched
    assert result['common_completed_new'] == 0
    assert result['common_budget_best_cost'] == dict(baseline=.9, improved=.9)
    settings = result['improved']['protocol']
    for field in ('initial_actor_sha256', 'source_plan_sha256', 'ppo_algorithm', 'conditions_sha256',
                  'acquisition', 'ankle_quota_disabled', 'asset_builder_sha256'):
        assert settings[field] == manifest.get(field, protocol.get(field))
    if baseline_seed != 42:
        assert result['protocol_differences']['seed'] == dict(baseline=17, improved=42)
    if baseline_method == 'legacy':
        assert result['warmup_difference_planned']['last_trial'] == 55
