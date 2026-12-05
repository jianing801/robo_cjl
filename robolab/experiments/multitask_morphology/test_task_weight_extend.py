"""Regression tests for extending explicitly frozen sensitivity groups, never re-running their prefix."""
import json
from pathlib import Path
import sys

import pytest

sys.path.insert(0,str(Path(__file__).resolve().parent))
import bo
import bo_continuous as ext


def test_extension_requires_explicit_completed_prefix_receipt(tmp_path):
    work=tmp_path/'groups/stairs_priority/search';work.mkdir(parents=True)
    with pytest.raises(ValueError,match='authorization'):
        ext.checked_sensitivity_extension(bo,work,70,None)


def completed_group(tmp_path, monkeypatch):
    monkeypatch.setattr(ext,'SENSITIVITY_EXTENSION_ENTRY_SHA256',bo.sha(Path(bo.__file__)))
    work=tmp_path/'groups/stairs_priority/search';work.mkdir(parents=True)
    cache=tmp_path/'measurements_cache';cache.mkdir()
    scoring=work.parent/'scoring';scoring.mkdir()
    conditions=bo.read_conditions(bo.PHYSICS_CONDITIONS);condition_hash=bo.digest(conditions)
    bo.freeze(scoring/'scoring.json',dict(conditions_sha256=condition_hash))
    actor=tmp_path/'actor.pt';actor.write_bytes(b'actor');source=tmp_path/'plan.json';source.write_text('{}')
    manifest=dict(kind='rpo_shared_continuous_bo_search_v2', total_trials=60, historical_trials=50,
        coordinator_sha256=ext.SENSITIVITY_EXTENSION_COORDINATOR_SHA256,
        original_protocol=dict(coordinator_sha256=ext.SENSITIVITY_EXTENSION_ENTRY_SHA256,
            conditions_sha256=condition_hash,scoring_sha256=bo.sha(scoring/'scoring.json'),updates=200,seed=42,
            initial_actor_sha256=bo.sha(actor),source_plan_sha256=bo.sha(source)),
        search_surrogate=dict(method='physical-matern'),first_zero_warmup_trial=51,ankle_quota_disabled=True,
        measurement_cache=str(cache.resolve()))
    bo.freeze(work/'manifest.json',manifest)
    candidates=[{}]*50
    for n in range(51,61):
        trial=work/f'trial_{n-1:04d}';trial.mkdir()
        key=(.2+n*.001,.35,'knee','ankle')
        material=ext.shared_measurement_trial(bo,cache,trial,key,source,actor,conditions,200,extension=True)
        folder=material/'candidate';folder.mkdir()
        report=folder/'bo_evaluation.json';bo.freeze(report,dict(student_sha256='test-final-actor'))
        bo.freeze(material/'measurement_completed.json',dict(report_sha256=bo.sha(report),actor_sha256='test-final-actor'))
        proposal=dict(trial_number=n,structure_key=list(key));bo.freeze(trial/'proposal.json',proposal)
        obs=dict(proposal,design_id='d'+str(n),evaluation=str(report),valid_pairs=1,joint_successes=1,complete_objectives=1,mean_objective=1/n)
        bo.freeze(trial/'observation.json',obs);candidates.append(ext.summary(obs))
    bo.freeze(work/'budget_0060.json',dict(trials=60,candidates=candidates,best_observed=obs))
    bo.freeze(work/'critic_warmup_transition.json',dict(first_zero_warmup_trial=51,previous_warmup=10,new_warmup=0,
        manifest_sha256=bo.sha(work/'manifest.json'),prefix=[],coordinator_sha256=ext.SENSITIVITY_EXTENSION_COORDINATOR_SHA256,
        entry_sha256=ext.SENSITIVITY_EXTENSION_ENTRY_SHA256))
    return work,manifest,cache,source,actor,conditions


def test_exact_extension_reuses_cache_and_cutoff_and_preserves_predecessor(tmp_path,monkeypatch):
    work,m,cache,source,actor,conditions=completed_group(tmp_path,monkeypatch)
    before={p:bo.sha(p) for p in work.glob('*.json')}
    proof=ext.authorize_sensitivity_extension(bo,work)
    assert ext.checked_sensitivity_extension(bo,work,70,m)==proof
    assert ext.cutoff_for_search(bo,work,work/'manifest.json',50,70,51,extension=proof)==51
    trial=work/'trial_0060';trial.mkdir();old=bo.read(work/'trial_0050/measurement_cache.json')
    key=bo.read(work/'trial_0050/observation.json')['structure_key']
    same=ext.shared_measurement_trial(bo,cache,trial,key,source,actor,conditions,200,extension=proof)
    assert str(same)==old['root']
    assert all(bo.sha(p)==h for p,h in before.items())
    # Existing authorization is idempotent even after an extension trial starts.
    assert ext.authorize_sensitivity_extension(bo,work)==proof
    with pytest.raises(ValueError):ext.checked_sensitivity_extension(bo,work,71,m)
    obs=work/'trial_0050/observation.json';j=bo.read(obs);j['mean_objective']=999;obs.write_text(json.dumps(j))
    with pytest.raises(ValueError):ext.checked_sensitivity_extension(bo,work,70,m)


def test_no_reuse_when_physical_source_or_old_budget_differs(tmp_path,monkeypatch):
    work,m,*_=completed_group(tmp_path,monkeypatch)
    ext.authorize_sensitivity_extension(bo,work)
    old=ext.measurement_sources
    monkeypatch.setattr(ext,'measurement_sources',lambda *a,**kw:dict(old(*a,**kw),**{'bo_capture.py':'different'}))
    with pytest.raises(ValueError,match='physical identity'):ext.checked_sensitivity_extension(bo,work,70,m)
