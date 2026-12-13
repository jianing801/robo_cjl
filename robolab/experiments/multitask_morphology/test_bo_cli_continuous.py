"""The canonical BO CLI routes current four- and five-metric searches."""
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
import bo
import bo_continuous


def test_search_cli_defaults_to_200_updates_and_routes_to_continuous(tmp_path, monkeypatch):
    conditions = bo.read_conditions(bo.PHYSICS_CONDITIONS)
    scoring = tmp_path/'scoring.json'
    scoring.write_text(json.dumps({'method': bo.ORIGINAL_RPO_FOUR_METRIC_METHOD, 'conditions_sha256': bo.digest(conditions),
        'benchmark': dict(ppo_algorithm=bo.CURRENT_PPO_ALGORITHM, native_ppo_settings=bo.CURRENT_PPO_SETTINGS, updates=200)}))
    source, actor = tmp_path/'plan', tmp_path/'actor'
    plan = {'marker': 'frozen plan'}
    output = tmp_path/'new_continuous'
    monkeypatch.setattr(bo, 'shared_input', lambda *args, **kwargs: (source, plan, actor))
    calls = []

    def continuous(b, a, work, donor_source, donor_plan, student, conditions_, **kwargs):
        calls.append((b, a, work))
        assert donor_source == source and donor_plan == plan and student == actor
        assert conditions_ == conditions
        assert callable(kwargs['prepare'])

    monkeypatch.setattr(bo_continuous, 'search', continuous)
    bo.main(['search', '--root', str(tmp_path), '--scoring', str(scoring), '--output', str(output)])
    (b, a, work), = calls
    assert b is bo and work == output.resolve()
    assert a.trials == 100 and a.updates == 200
    assert a.ppo_algorithm == bo.CURRENT_PPO_ALGORITHM
    assert a.history is None and a.history_budget is None and a.allowed_ankles is None


@pytest.mark.parametrize('method', ['physical-matern', 'categorical-price'])
def test_exact_price_search_uses_separate_output_and_only_four_metrics(tmp_path, monkeypatch, method):
    conditions = bo.read_conditions(bo.PHYSICS_CONDITIONS)
    scoring = tmp_path/'scoring.json'
    record = dict(method=bo.ORIGINAL_RPO_FOUR_METRIC_METHOD, conditions_sha256=bo.digest(conditions),
                  benchmark=dict(ppo_algorithm=bo.CURRENT_PPO_ALGORITHM, native_ppo_settings=bo.CURRENT_PPO_SETTINGS, updates=200))
    scoring.write_text(json.dumps(record))
    monkeypatch.setattr(bo, 'shared_input', lambda *args, **kw: (None, {}, None))
    paths = []
    monkeypatch.setattr(bo, 'search', lambda a, work, *args: paths.append(work))
    args = ['search', '--root', str(tmp_path), '--scoring', str(scoring)]
    bo.main(args)
    bo.main([*args, '--surrogate', method])
    assert paths[0] != paths[1] and method.replace('-', '_') in paths[1].name
    record['method'] = bo.ORIGINAL_RPO_FIVE_METRIC_METHOD
    scoring.write_text(json.dumps(record))
    with pytest.raises(ValueError, match='four'):
        bo.main([*args, '--surrogate', method])


@pytest.mark.parametrize(('profile', 'legacy', 'expected'), [
    ('four', None, 'four_price'), ('five', None, 'five'),
    ('five', 'same', 'four'), ('five', 'different', 'five'),
])
def test_default_search_output_uses_scoring_profile(tmp_path, monkeypatch, profile, legacy, expected):
    conditions = bo.read_conditions(bo.PHYSICS_CONDITIONS)
    scoring = tmp_path/'scoring.json'
    method = bo.ORIGINAL_RPO_FOUR_METRIC_METHOD if profile == 'four' else bo.ORIGINAL_RPO_FIVE_METRIC_METHOD
    scoring.write_text(json.dumps(dict(method=method, conditions_sha256=bo.digest(conditions),
        benchmark=dict(ppo_algorithm=bo.CURRENT_PPO_ALGORITHM, native_ppo_settings=bo.CURRENT_PPO_SETTINGS,
                       updates=200))))
    suffix = '_metrics_pcgrad_ppo200_fixed_terrain_6144_all_mirror_200hz'
    if legacy:
        old = tmp_path/'bo'/('search_continuous_four'+suffix)
        old.mkdir(parents=True)
        (old/'manifest.json').write_text(json.dumps(dict(kind='rpo_shared_continuous_bo_search_v2',
            original_protocol=dict(scoring_sha256=bo.sha(scoring) if legacy == 'same' else 'a'*64))))
    monkeypatch.setattr(bo, 'shared_input', lambda *a, **kw: ('plan', {}, 'actor'))
    calls = []
    monkeypatch.setattr(bo, 'search', lambda a, work, *rest: calls.append(work))
    bo.main(['search','--root',str(tmp_path),'--scoring',str(scoring)])
    assert calls == [tmp_path/'bo'/('search_continuous_'+expected+suffix)]


def test_profile_routing_change_preserves_exact_old_manifest_without_rewriting(tmp_path):
    old = 'b1abcfd0600e584aec26085690e97296b7181adc58fb91a2cddaebe2dbcb130a'
    current = bo.sha(Path(bo.__file__))
    path = tmp_path/'manifest.json'
    protocol = dict(kind='rpo_shared_continuous_bo_search_v2', original_protocol=dict(
        coordinator_sha256=old, scoring_sha256='1'*64), total_trials=100)
    candidate = dict(kind='rpo_bo_candidate_v1', sources={'bo.py':old}, updates=200)
    for identity, active, writer in [
        (protocol, dict(protocol,original_protocol=dict(protocol['original_protocol'],coordinator_sha256=current)),bo.freeze),
        (candidate, dict(candidate,sources={'bo.py':current}),bo.freeze_candidate_manifest),
    ]:
        path.write_text(json.dumps(identity))
        before = path.read_bytes()
        writer(path,active)
        assert path.read_bytes() == before
        with pytest.raises(ValueError):
            writer(path,dict(active,unrelated_change=True))


@pytest.mark.parametrize('method', ['post_finetune_panel50','post_finetune_original_rpo','post_finetune_original_rpo_four_metrics'])
def test_search_cli_rejects_retired_percentile_default(tmp_path, method):
    conditions = bo.read_conditions(bo.PHYSICS_CONDITIONS)
    scoring = tmp_path/'scoring.json'
    scoring.write_text(json.dumps({'method': method, 'conditions_sha256': bo.digest(conditions)}))
    with pytest.raises((ValueError, SystemExit)):
        bo.main(['search', '--root', str(tmp_path), '--scoring', str(scoring), '--trials', '100'])


@pytest.mark.parametrize('old_native', [False, True, 'v4', 'fixed_amp_only', 'fixed_all_4096', 'fixed_all_4096_zero_warmup'])
def test_search_cli_rejects_old_ppo_before_any_worker(tmp_path, monkeypatch, old_native):
    from finetune_settings import NATIVE_PPO_ALGORITHM_V3, NATIVE_PPO_SETTINGS_V3
    conditions = bo.read_conditions(bo.PHYSICS_CONDITIONS)
    scoring = tmp_path/'scoring.json'
    benchmark = (dict(ppo_algorithm=NATIVE_PPO_ALGORITHM_V3,
                      native_ppo_settings=NATIVE_PPO_SETTINGS_V3) if old_native else {})
    if old_native=='v4':
        benchmark=dict(ppo_algorithm=bo.NATIVE_PPO_ALGORITHM,native_ppo_settings=bo.NATIVE_PPO_SETTINGS)
    if old_native in ('fixed_all_4096', 'fixed_all_4096_zero_warmup'):
        warmup = 0 if old_native.endswith('zero_warmup') else 10
        benchmark = dict(ppo_algorithm=bo.ALL_FIXED_STD_ALGORITHM, updates=200,
                         native_ppo_settings=bo.candidate_settings(bo.ALL_FIXED_STD_ALGORITHM, warmup))
    if old_native=='fixed_amp_only':
        algorithm='shared_native_ppoamp_expert_prior_pcgrad_fixed_amp_std'
        benchmark=dict(ppo_algorithm=algorithm,native_ppo_settings=bo.NATIVE_PPO_PROFILES[algorithm])
    scoring.write_text(json.dumps({'method': bo.ORIGINAL_RPO_FOUR_METRIC_METHOD,
                                  'conditions_sha256': bo.digest(conditions), 'benchmark': benchmark}))
    monkeypatch.setattr(bo, 'shared_input', lambda *args, **kwargs: pytest.fail('old scoring cannot launch new BO'))
    with pytest.raises(ValueError, match='Scheme B BO'):
        bo.main(['search', '--root', str(tmp_path), '--scoring', str(scoring)])


def test_search_pause_prevents_candidate_and_native_measurement_start(tmp_path):
    search_root = tmp_path/'search'
    search_root.mkdir()
    (search_root/'USER_PAUSED').touch()
    candidate = search_root/'trial_0050'/'candidate'
    a = SimpleNamespace(search_root=search_root, resume_paused=False)
    with pytest.raises(KeyboardInterrupt):
        bo.evaluate(a, candidate, None, None, None, None, None)
    assert not candidate.exists()
    with pytest.raises(KeyboardInterrupt):
        bo.evaluate_native(candidate, None, None, None, None, None, 0, 1800, pause_root=search_root)
    assert not candidate.exists()


@pytest.mark.parametrize('relabel', [False, True])
def test_search_rejects_previous_fixed_terrain_without_backpack_mirror(tmp_path, relabel):
    from finetune_settings import PREVIOUS_TERRAIN_ALGORITHM as previous
    old = bo.candidate_settings(previous, 0)
    assert old['symmetry_tasks'] == ['stairs', 'run']
    assert bo.expected_bo_layout(previous) == bo.MIXED_BO_LAYOUT
    assert previous != bo.CURRENT_PPO_ALGORITHM
    benchmark = dict(ppo_algorithm=bo.CURRENT_PPO_ALGORITHM if relabel else previous,
                     native_ppo_settings=old, updates=200)
    scoring = tmp_path/'old_scoring.json'
    bo.freeze(scoring, dict(method=bo.ORIGINAL_RPO_FOUR_METRIC_METHOD, benchmark=benchmark))
    with pytest.raises(ValueError, match='requires its own'):
        bo.main(['search', '--root', str(tmp_path), '--scoring', str(scoring)])


def test_default_scoring_selects_four_price_and_not_archived_torque(tmp_path, monkeypatch):
    conditions = bo.read_conditions(bo.PHYSICS_CONDITIONS)
    benchmark = dict(ppo_algorithm=bo.CURRENT_PPO_ALGORITHM, native_ppo_settings=bo.CURRENT_PPO_SETTINGS,
                     updates=200)
    root = tmp_path/'bo'
    old = root/'scoring_original_rpo_four_metrics_pcgrad_ppo200_fixed_terrain_6144_all_mirror'/'scoring.json'
    fresh = root/'scoring_original_rpo_four_price_metrics_pcgrad_ppo200_fixed_terrain_6144_all_mirror'/'scoring.json'
    for path, method in [(old, 'post_finetune_original_rpo_four_metrics'),
                         (fresh, bo.ORIGINAL_RPO_FOUR_METRIC_METHOD)]:
        path.parent.mkdir(parents=True)
        path.write_text(json.dumps(dict(method=method, conditions_sha256=bo.digest(conditions),
                                        benchmark=benchmark)))
    monkeypatch.setattr(bo, 'shared_input', lambda *a, **kw: ('plan', {}, 'actor'))
    calls = []
    monkeypatch.setattr(bo, 'search', lambda a, work, *rest: calls.append((a.scoring, work)))
    bo.main(['search','--root',str(tmp_path)])
    assert calls == [(fresh, root/'search_continuous_four_price_metrics_pcgrad_ppo200_fixed_terrain_6144_all_mirror_200hz')]
