"""Unified continuous BO from 50 initial or more committed observations."""
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
import bo
import bo_continuous as extension

SCHEMA = dict(ranges_m=dict(thigh=[.2, .4], calf=[.25, .45]),
               knees=[f'k{i}' for i in range(5)], ankles=[f'a{i}' for i in range(5)])


@pytest.mark.parametrize('subset, knee_subset, expected_pairs',[(None,None,25), (['DM-J4340P-2EC','DM-J4340P-2EC-V1.1-48V','DM-J6216P-2EC'],None,15), (['DM-J4340P-2EC','DM-J4340P-2EC-V1.1-48V','DM-J6216P-2EC'],['k0','k1','k2','k3'],12)])
def test_continuous_proposal_fits_all_history_and_retains_global_ei(monkeypatch, subset, knee_subset, expected_pairs):
    import numpy as np
    from rough_bo import constrained_gp

    schema = dict(SCHEMA, ankles=['DM-J4340P-2EC', 'DM-J4340P-2EC-V1.1-48V', 'DM-J6216P-2EC',
                                  'RS06', 'DM-J8009P-2EC-V1.1'])
    observations = [dict(params=dict(thigh_m=.2+i*.002, calf_m=.3, knee_motor='k0',
                                     ankle_motor=schema['ankles'][4 if i == 0 else i % 5]),
                         feasible=True, objective=.7513+i*.001) for i in range(100)]
    class Surrogate:
        def __init__(self, ranges, knees, ankles, **kwargs):
            assert (ranges, knees, ankles) == (schema['ranges_m'], schema['knees'], schema['ankles'])
            assert kwargs == {'seed': 42, 'objective_key': 'objective'}
            self.performance_count = self.feasibility_count = self.feasible_count = 100
            self.best = .7513
            self.regressor = SimpleNamespace(kernel_='test')
            self.classifier = None
            self.fit_warnings = []
        def fit(self, data):
            assert data is observations
            self.X = self.encode([r['params'] for r in data])
        def decode(self, X):
            return [dict(thigh_m=.2 + x[0]*.2, calf_m=.25 + x[1]*.2,
                         knee_motor=schema['knees'][int(x[2])], ankle_motor=schema['ankles'][int(x[3])])
                    for x in np.asarray(X)]
        def encode(self, params):
            return np.asarray([[(r['thigh_m']-.2)/.2, (r['calf_m']-.25)/.2,
                                schema['knees'].index(r['knee_motor']), schema['ankles'].index(r['ankle_motor'])]
                               for r in params])
        def acquisition(self, X):
            X = np.asarray(X)
            assert np.all(X[:, 3] < (3 if subset is not None else 5))
            assert np.all(X[:,2] < (4 if knee_subset is not None else 5))
            return 10 - (X[:, 0] - .999)**2 - (X[:, 1] - .397801214)**2 - (X[:,2]-4)**2 - (X[:,3]-(2 if subset is not None else 4))**2
        def predict(self, X):
            return np.full(len(X), .76), np.full(len(X), .03), np.full(len(X), .95)
    monkeypatch.setattr(constrained_gp, 'ConstrainedSurrogate', Surrogate)
    k, audit = extension.propose(schema, observations, {extension.key(o['params'], schema) for o in observations}, 42, allowed_ankles=subset, **({'allowed_knees': knee_subset} if knee_subset is not None else {}))
    assert k[:2] == pytest.approx((.3998, .3295602428), abs=1e-6)
    assert k[2:] == ('k3' if knee_subset is not None else 'k4', 'DM-J6216P-2EC' if subset is not None else 'DM-J8009P-2EC-V1.1')
    assert audit['global_best_observed_composite_cost'] == .7513
    assert audit['predicted_composite_cost'] == .76
    assert 'predicted_mae_mps' not in audit
    assert audit['motor_pairs'] == expected_pairs
    if knee_subset is not None: assert audit['allowed_knees'] == knee_subset
    assert audit['fit_performance_rows'] == 100

def test_canonical_rounded_duplicate_is_rejected():
    p = dict(thigh_m=.4, calf_m=.32956024281234, knee_motor='k4', ankle_motor='a4')
    k = extension.key(p, SCHEMA)
    assert k == (.4, .3295602428, 'k4', 'a4')
    with pytest.raises(ValueError, match='already evaluated'):
        extension.checked_key(k, SCHEMA, {k})
    with pytest.raises(ValueError):
        extension.checked_key((.41, .32956, 'k4', 'a4'), SCHEMA, set())
    with pytest.raises(ValueError):
        extension.checked_key((.4, .32956, 'k4', 'unknown'), SCHEMA, set())


def test_history_source_separate(tmp_path):
    historical = tmp_path/'history'
    output = tmp_path/'separate_continuous'
    extension.check_separation(historical, output)
    for invalid in (historical, historical/'new', tmp_path):
        with pytest.raises(ValueError, match='separate'):
            extension.check_separation(historical, invalid)


def test_trial_materialization_exact_key_reuses_only_matching_bank(tmp_path):
    grid = {(.4, .3, 'k0', 'a0'): dict(design_ids={'stairs':'exact', 'backpack':'other1', 'run':'other2'})}
    donor = tmp_path/'donor'
    donor_plan = {'schema':SCHEMA}
    def prepare(*args):
        assert tuple(args[-1]) == (.4, .3295602428, 'k0', 'a0')
        return tmp_path/'new_plan', {'assets':1}, 'generated'
    assert extension.materialize(None, None, tmp_path, donor, donor_plan, tuple(grid)[0], grid, prepare) == (
        donor, donor_plan, 'exact')
    assert extension.materialize(None, None, tmp_path, donor, donor_plan, (.4, .3295602428, 'k0', 'a0'),
                                 grid, prepare) == (tmp_path/'new_plan', {'assets':1}, 'generated')


def test_verify_old_trial_is_read_only_and_checks_native_reports(tmp_path, monkeypatch):
    root = tmp_path/'trial_0050'/'candidate'
    root.mkdir(parents=True)
    benchmark = dict(source_plan_sha256='source', initial_actor_sha256='actor', updates=200)
    report = dict(candidate=dict(design_ids=dict(stairs='id', backpack='b',run='r'),
                                 structure_key=[.4, .3, 'k0', 'a0']))
    file = root/'bo_evaluation.json'
    file.write_text(json.dumps(report))
    before = file.read_bytes()
    calls = []
    def initial(path, evidence, bench):
        assert path == file and evidence['sha256'] == bo.sha(file) and bench == benchmark
        return report
    monkeypatch.setattr(bo, 'initial_report', initial)
    def check(folder, value, bench, conditions, tuning):
        calls.append((folder, value, bench, conditions, tuning))
        return report
    monkeypatch.setattr(bo, 'checked_candidate_measurements', check)
    monkeypatch.setattr(bo, 'evaluate', lambda *args: pytest.fail('history must never evaluate'))
    got = extension.verify_candidate(bo, root, benchmark, dict(test='200Hz'))
    assert got == report
    assert calls == [(root,report,benchmark,dict(test='200Hz'),root/'tuning')]
    assert file.read_bytes() == before


def test_offgrid_native_usd_evidence_from_actual_completed_session(tmp_path):
    tuning = tmp_path/'tuning'
    checkpoint = tuning/'checkpoints/update_000100.json'
    checkpoint.parent.mkdir(parents=True)
    bo.freeze(checkpoint, dict(training_reward={'session_id':'actual_session'}))
    ids = dict(stairs='s', backpack='b', run='r')
    for task, identity in ids.items():
        session = tuning/'attempts/actual_session'/task
        asset = session/'native_assets'/task/identity
        asset.mkdir(parents=True)
        (asset/'.asset_hash').write_text('exact')
        (asset/'config.yaml').write_text('cfg')
        usd = asset/('robot_with_backpack.usd' if task=='backpack' else 'rpo.usd')
        usd.write_text('usd')
        bo.freeze(session/'asset_cache_audit.json', [dict(design=identity, cache=str(asset),
                                                         exact_hash='exact', reused=False)])
    evidence = extension.native_usd_evidence(bo, tmp_path, 100, ids)
    assert evidence['training_session'] == 'actual_session'
    assert set(evidence['tasks']) == set(ids)
    assert evidence['tasks']['backpack']['design_id'] == 'b'
    (tuning/'attempts/actual_session/run/native_assets/run/r/.asset_hash').write_text('wrong')
    with pytest.raises(ValueError, match='Native USD'):
        extension.native_usd_evidence(bo, tmp_path, 100, ids)

def synthetic_initial(tmp_path, monkeypatch):
    panel = tmp_path/'50panel'; panel.mkdir()
    source = tmp_path/'plan.json'; source.write_text('{}')
    actor = tmp_path/'actor.pt'; actor.write_text('actor')
    scoring = tmp_path/'scoring.json'; scoring.write_text('{}')
    a = SimpleNamespace(history=None, history_budget=None, scoring=scoring, updates=200, seed=42,
                        trials=51, allowed_ankles=None, resume_paused=False)
    keys = [(round(.2+i*.003,10),.3,'k0','a0') for i in range(50)]
    grid = {k:dict(key=list(k),design_ids={t:f'{t}-{i}' for t in bo.TASKS}) for i,k in enumerate(keys)}
    plan = {'schema':SCHEMA}
    conditions = {'fixed':'test'}
    reports = {}
    evidence = []
    for i,k in enumerate(keys):
        p = panel/f'report-{i}.json'
        r = dict(candidate=dict(structure_key=list(k),design_ids=grid[k]['design_ids']),ppo_updates=200,
                 objective=1+i*.001)
        p.write_text(json.dumps(r)); reports[p] = r
        evidence.append(dict(report=p.name,sha256=bo.sha(p)))
    benchmark = dict(source_plan_sha256=bo.sha(source), initial_actor_sha256=bo.sha(actor),updates=200,
                     reports=evidence)
    monkeypatch.setattr(bo,'read_search_benchmark',lambda *args:(panel,benchmark))
    monkeypatch.setattr(bo,'calibration_keys',lambda:keys)
    monkeypatch.setattr(bo,'initial_report',lambda p,e,b:reports[p])
    monkeypatch.setattr(bo,'required_panel_pairs',lambda c:{(0,0)})
    def score(bo_,report,scoring_,conditions_):
        cost=report['objective']
        return dict(observations=[dict(objective=cost,feasible=True)],valid_pairs=1,joint_successes=1,
                    complete_objectives=1,mean_objective=cost)
    monkeypatch.setattr(extension,'score_report',score)
    monkeypatch.setattr(extension,'scoring_protocol',lambda *args:None)
    monkeypatch.setattr(extension,'grid_lookup',lambda *args:grid)
    return a,source,plan,actor,conditions,grid,reports


def test_initial50_only_and_new_trial_51_then_resume(tmp_path,monkeypatch):
    a,source,plan,actor,conditions,grid,reports=synthetic_initial(tmp_path,monkeypatch)
    out=tmp_path/'search';out.mkdir()
    k=(.4,.3295602428,'k4','a4'); calls=[]
    native_source=tmp_path/'candidate_plan.json';native_source.write_text('{}')
    native_plan={'schema':SCHEMA,'teachers':{task:{'design_ids':[task]} for task in bo.TASKS}}
    def propose(schema,obs,seen,seed,allowed_ankles=None):
        assert len(obs)==50 and len(seen)==50 and allowed_ankles==SCHEMA['ankles']
        calls.append('propose'); return k,{'continuous':True}
    def prepare(*args):
        calls.append('prepare');assert args[-1]==k
        return native_source,native_plan,'stairs'
    candidate_report=dict(candidate=dict(structure_key=list(k),design_ids={t:t for t in bo.TASKS}),
                          ppo_updates=200,objective=.8)
    def evaluate(a,folder,*args):
        calls.append('evaluate');folder.mkdir();bo.freeze(folder/'bo_evaluation.json',candidate_report)
        return candidate_report
    monkeypatch.setattr(extension,'propose',propose)
    monkeypatch.setattr(bo,'load_plan',lambda _:native_plan)
    monkeypatch.setattr(bo,'evaluate',evaluate)
    monkeypatch.setattr(extension,'native_usd_evidence',lambda *args:{'valid':True})
    monkeypatch.setattr(extension,'verify_materialized',lambda *args:(native_source,native_plan,'stairs'))
    monkeypatch.setattr(extension,'verify_candidate',lambda *args:candidate_report)
    extension.search(bo,a,out,source,plan,actor,conditions,prepare=prepare)
    assert calls==['propose','prepare','evaluate']
    assert bo.read(out/'trial_0050/proposal.json')['trial_number']==51
    budget=bo.read(out/'budget_0051.json')
    assert budget['trials']==51 and budget['best_observed']['mean_objective']==.8
    assert bo.read(out/'manifest.json')['historical_trials']==50
    extension.search(bo,a,out,source,plan,actor,conditions,prepare=prepare)
    assert calls==['propose','prepare','evaluate']
    # Same scientific/source fields with an exact old coordinator identity can
    # replay a pre-quota smoke run without introducing its new policy.
    manifest=bo.read(out/'manifest.json')
    assert 'ankle_quota' not in manifest
    manifest['coordinator_sha256']=sorted(extension.PRE_QUOTA_COORDINATOR_SHA256)[0]
    path=out/'manifest.json'
    path.write_text(json.dumps(manifest))
    old=path.read_bytes()
    extension.search(bo,a,out,source,plan,actor,conditions,prepare=prepare)
    assert path.read_bytes()==old and calls==['propose','prepare','evaluate']
    manifest['coordinator_sha256']='0'*64
    path.write_text(json.dumps(manifest))
    with pytest.raises(ValueError,match='identity differs'):
        extension.search(bo,a,out,source,plan,actor,conditions,prepare=prepare)

def test_completed_history_import_same_protocol_read_only(tmp_path,monkeypatch):
    a,source,plan,actor,conditions,grid,reports=synthetic_initial(tmp_path,monkeypatch)
    old=tmp_path/'old';old.mkdir();a.history=old;a.history_budget=51;a.trials=52
    a0=SimpleNamespace(**{**vars(a),'history':None,'history_budget':None})
    results,_,_=extension.load_history(bo,a0,source,plan,actor,conditions,{},grid)
    manifest=extension.history_identity(bo,a,source,actor,conditions)
    manifest['coordinator_sha256']='a'*64  # historical coordinator, not rewritten current version
    bo.freeze(old/'manifest.json',manifest)
    trial=old/'trial_0050';candidate=trial/'candidate';candidate.mkdir(parents=True)
    k=(.4,.3295602428,'k4','a4'); report=dict(candidate=dict(structure_key=list(k),design_ids={t:t for t in bo.TASKS}),ppo_updates=200,objective=.8)
    proposal=dict(kind='continuous_bo_proposal_v1',trial_number=51,structure_key=list(k),existing_grid_design_id=None,acquisition={})
    bo.freeze(trial/'proposal.json',proposal)
    bo.freeze(candidate/'bo_evaluation.json',report)
    row=dict(proposal,design_id='stairs',evaluation=str(candidate/'bo_evaluation.json'),**extension.score_report(bo,report,{},conditions))
    bo.freeze(trial/'observation.json',row)
    bo.freeze(candidate/'native_asset_evidence.json',{'valid':True})
    results.append(row)
    bo.freeze(old/'budget_0051.json',dict(trials=51,best_observed=row,candidates=[extension.summary(r) for r in results]))
    before={p:bo.sha(p) for p in old.rglob('*.json')}
    native_source=tmp_path/'candidate_plan.json';native_source.write_text('{}')
    native_plan={'schema':SCHEMA,'teachers':{t:{'design_ids':[t]} for t in bo.TASKS}}
    monkeypatch.setattr(extension,'verify_materialized',lambda *args:(native_source,native_plan,'stairs'))
    monkeypatch.setattr(extension,'verify_candidate',lambda *args:report)
    monkeypatch.setattr(extension,'native_usd_evidence',lambda *args:{'valid':True})
    monkeypatch.setattr(bo,'evaluate',lambda *args:pytest.fail('historical replay must not evaluate'))
    got,obs,evidence=extension.load_history(bo,a,source,plan,actor,conditions,{},grid)
    assert len(got)==len(obs)==51 and got[-1]==row
    assert evidence['budget_sha256']==bo.sha(old/'budget_0051.json')
    assert {p:bo.sha(p) for p in old.rglob('*.json')}==before
    manifest['scoring_sha256']='wrong';(old/'manifest.json').write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match='scoring'):
        extension.load_history(bo,a,source,plan,actor,conditions,{},grid)


def test_import_inherited_offgrid_budget_keeps_earlier_paths(tmp_path,monkeypatch):
    a,source,plan,actor,conditions,grid,reports=synthetic_initial(tmp_path,monkeypatch)
    old=tmp_path/'old';old.mkdir()
    initial,_,initial_evidence=extension.load_history(bo,a,source,plan,actor,conditions,{},grid)
    native_source=tmp_path/'native_plan.json';native_source.write_text('{}')
    native_plan={'schema':SCHEMA,'teachers':{t:{'design_ids':[t]} for t in bo.TASKS}}
    k1=(.4,.3295602428,'k4','a4'); k2=(.39,.3271234567,'k4','a1')
    reports_by_path={}

    def committed(root,i,k,cost):
        trial=root/f'trial_{i:04d}';candidate=trial/'candidate';candidate.mkdir(parents=True)
        r=dict(candidate=dict(structure_key=list(k),design_ids={t:t+str(i) for t in bo.TASKS}),
               ppo_updates=200,objective=cost)
        # Stub IDs by trial; actual source/asset checks have separate tests.
        reports_by_path[candidate]=(native_source,{'schema':SCHEMA,'teachers':{t:{'design_ids':[t+str(i)]} for t in bo.TASKS}},'stairs'+str(i),r)
        proposal=dict(kind='continuous_bo_proposal_v1',trial_number=i+1,structure_key=list(k),existing_grid_design_id=None,acquisition={})
        bo.freeze(trial/'proposal.json',proposal);bo.freeze(candidate/'bo_evaluation.json',r)
        row=dict(proposal,design_id='stairs'+str(i),evaluation=str(candidate/'bo_evaluation.json'),
                 **extension.score_report(bo,r,{},conditions))
        bo.freeze(trial/'observation.json',row);bo.freeze(candidate/'native_asset_evidence.json',{'valid':True})
        return row
    def materialized(bo_,trial,*args):
        return reports_by_path[trial/'candidate'][:3]
    monkeypatch.setattr(extension,'verify_materialized',materialized)
    monkeypatch.setattr(extension,'verify_candidate',lambda bo_,folder,*args:reports_by_path[folder][3])
    monkeypatch.setattr(extension,'native_usd_evidence',lambda *args:{'valid':True})
    first=committed(old,50,k1,.8)
    proto=extension.history_identity(bo,a,source,actor,conditions)
    bo.freeze(old/'manifest.json',dict(original_protocol=proto,kind='rpo_shared_continuous_bo_search_v2',
          historical_trials=50, history_sha256='placeholder'))
    bo.freeze(old/'verified_history_0050.json',initial_evidence)
    m=bo.read(old/'manifest.json');m['history_sha256']=bo.sha(old/'verified_history_0050.json')
    (old/'manifest.json').write_text(json.dumps(m))
    bo.freeze(old/'budget_0051.json',dict(trials=51,best_observed=first,candidates=[extension.summary(r) for r in initial+[first]]))
    a.history=old;a.history_budget=None;a.trials=52
    history,_,evidence=extension.load_history(bo,a,source,plan,actor,conditions,{},grid)
    extended=tmp_path/'extended';extended.mkdir()
    bo.freeze(extended/'verified_history_0051.json',evidence)
    bo.freeze(extended/'manifest.json',dict(kind='rpo_shared_continuous_bo_extension_v1', original_protocol=proto,
           historical_trials=51,history_sha256=bo.sha(extended/'verified_history_0051.json')))
    second=committed(extended,51,k2,.9)
    bo.freeze(extended/'budget_0052.json',dict(trials=52,best_observed=first,candidates=[extension.summary(r) for r in history+[second]]))
    a.history=extended;a.trials=53;a.allowed_ankles=['a1']
    history,observations,new_evidence=extension.load_history(bo,a,source,plan,actor,conditions,{},grid)
    assert len(history)==len(observations)==52
    assert history[-2:]==[first,second]
    assert new_evidence['records'][-2]['report']==first['evaluation']
    assert observations[-2]['params']['ankle_motor']=='a4'  # excluded for future proposals only
    p=old/'trial_0050/observation.json';v=bo.read(p);v['mean_objective']=.7;p.write_text(json.dumps(v))
    with pytest.raises(ValueError,match='identity changed'):
        extension.load_history(bo,a,source,plan,actor,conditions,{},grid)


def test_old_discrete_output_rejected_before_any_new_receipt(tmp_path, monkeypatch):
    a,source,plan,actor,conditions,grid,reports=synthetic_initial(tmp_path,monkeypatch)
    old=tmp_path/'old';old.mkdir()
    bo.freeze(old/'manifest.json',extension.history_identity(bo,a,source,actor,conditions))
    bo.freeze(old/'budget_0100.json',{'unchanged':True})
    snapshot={p:bo.sha(p) for p in old.iterdir()}
    monkeypatch.setattr(extension,'load_history',lambda *args:pytest.fail('must reject old output before evaluation history reads'))
    with pytest.raises(ValueError,match='existing output'):
        extension.search(bo,a,old,source,plan,actor,conditions)
    assert {p:bo.sha(p) for p in old.iterdir()}==snapshot


def test_resume_new_manifest_requires_existing_matching_receipt(tmp_path,monkeypatch):
    a,source,plan,actor,conditions,grid,reports=synthetic_initial(tmp_path,monkeypatch)
    out=tmp_path/'continuous';out.mkdir()
    bo.freeze(out/'manifest.json',{'kind':'rpo_shared_continuous_bo_search_v2','historical_trials':100})
    bo.freeze(out/'verified_history_0100.json',{'records':'original'})
    before={p:bo.sha(p) for p in out.iterdir()}
    with pytest.raises(ValueError,match='Frozen BO history'):
        extension.search(bo,a,out,source,plan,actor,conditions)
    assert {p:bo.sha(p) for p in out.iterdir()}==before


def test_fresh_formal_ankle_quota_minimum_then_capped_ce_i():
    allowed = SCHEMA['ankles']
    policy = extension.ankle_quota_policy(50,100,allowed,imported=False)
    assert policy['minimum_per_ankle']==5 and policy['maximum_per_ankle']==15
    assert policy['coverage_trials']==25
    counts = dict.fromkeys(allowed,0)
    for ordinal in range(50):
        gate = extension.quota_gate(policy,allowed,counts,ordinal)
        assert gate['completed_counts']==counts
        assert gate['phase']==('minimum_coverage' if ordinal<25 else 'capped_improvement')
        threshold = 5 if ordinal<25 else 15
        assert gate['eligible_ankles']==[a for a in allowed if counts[a]<threshold]
        if ordinal==25:
            assert counts==dict.fromkeys(allowed,5)
        counts[gate['eligible_ankles'][0]]+=1  # simulate maximal acquisition tie preference
    assert counts==dict(zip(allowed,[15,15,10,5,5]))
    assert sum(counts.values())==50


def test_ankle_quota_only_formal_fresh_and_feasible_subsets():
    assert extension.ankle_quota_policy(50,51,SCHEMA['ankles'],imported=False) is None
    assert extension.ankle_quota_policy(100,110,SCHEMA['ankles'],imported=True) is None
    assert extension.ankle_quota_policy(50,100,SCHEMA['ankles'],imported=True) is None
    for n in (1,2,3):
        with pytest.raises(ValueError,match='quota'):
            extension.ankle_quota_policy(50,100,SCHEMA['ankles'][:n],imported=False)
    allowed=SCHEMA['ankles'][:4]
    policy=extension.ankle_quota_policy(50,100,allowed,imported=False)
    assert policy['coverage_trials']==20
    counts=dict.fromkeys(allowed,0)
    for ordinal in range(50):
        gate=extension.quota_gate(policy,allowed,counts,ordinal)
        counts[gate['eligible_ankles'][0]]+=1
    assert counts==dict(zip(allowed,[15,15,15,5]))


def test_frozen_quota_prefix_reconstructs_completed_counts_and_rejects_bad_pending(tmp_path):
    allowed=SCHEMA['ankles']
    policy=extension.ankle_quota_policy(50,100,allowed,imported=False)
    counts=dict.fromkeys(allowed,0)
    for ordinal in range(6):
        trial=tmp_path/f'trial_{50+ordinal:04d}';trial.mkdir()
        gate=extension.quota_gate(policy,allowed,counts,ordinal)
        motor=gate['eligible_ankles'][0]
        proposal=dict(trial_number=51+ordinal,structure_key=[.4,.31,'k0',motor],ankle_quota=gate,
                      acquisition=dict(allowed_ankles=gate['eligible_ankles']))
        bo.freeze(trial/'proposal.json',proposal)
        if ordinal<5:
            bo.freeze(trial/'observation.json',dict(proposal,complete=True))
            counts[motor]+=1
    assert extension.verify_quota_prefix(bo,tmp_path,50,100,policy,allowed)==counts
    p=tmp_path/'trial_0055/proposal.json'
    frozen=bo.read(p);frozen['structure_key'][3]=allowed[0]
    p.write_text(json.dumps(frozen))
    with pytest.raises(ValueError,match='quota'):
        extension.verify_quota_prefix(bo,tmp_path,50,100,policy,allowed)

def test_full_formal_quota_search_resumes_and_counts_only_committed_new_trials(tmp_path,monkeypatch):
    a,source,plan,actor,conditions,grid,reports=synthetic_initial(tmp_path,monkeypatch)
    a.trials=100
    out=tmp_path/'formal';out.mkdir()
    proposed,prepared,accepted=[],[],[]
    interrupted=False
    allowed=SCHEMA['ankles']
    policy=extension.ankle_quota_policy(50,100,allowed,imported=False)

    def propose(schema,obs,seen,seed,allowed_ankles=None):
        assert len(obs)==len(seen)==50+len(proposed)
        counts=dict.fromkeys(allowed,0)
        for k in proposed:
            counts[k[3]]+=1
        gate=extension.quota_gate(policy,allowed,counts,len(proposed))
        assert allowed_ankles==gate['eligible_ankles']
        k=(.4,round(.31+len(proposed)*.0001,10),'k4',allowed_ankles[0])
        proposed.append(k)
        return k,dict(allowed_ankles=allowed_ankles,global_best_observed_composite_cost=min(o['objective'] for o in obs))

    def prepare(bo_,args,where,donor,donor_plan,k):
        prepared.append(k)
        where.mkdir(exist_ok=True)
        number=where.parent.name
        p=where/'candidate_plan.json'
        native_plan=dict(schema=SCHEMA,selected_structure_keys=[list(k)],
                         teachers={task:{'design_ids':[task+number]} for task in bo.TASKS})
        bo.freeze(p,native_plan)
        return p,native_plan,'stairs'+number

    def evaluate(args,folder,source,native_plan,actor,design_id,conditions):
        nonlocal interrupted
        if len(accepted)==17 and not interrupted:
            interrupted=True
            raise RuntimeError('simulated interruption with frozen pending proposal')
        ids={t:spec['design_ids'][0] for t,spec in native_plan['teachers'].items()}
        k=native_plan['selected_structure_keys'][0]
        assert design_id==ids['stairs']
        report=dict(candidate=dict(structure_key=k,design_ids=ids),ppo_updates=200,
                    objective=.9+.001*len(accepted))
        folder.mkdir()
        bo.freeze(folder/'bo_evaluation.json',report)
        accepted.append(tuple(k))
        return report

    def verified(bo_,trial,*args):
        p=trial/'assets/candidate_plan.json'
        native_plan=bo.read(p)
        return p,native_plan,native_plan['teachers']['stairs']['design_ids'][0]

    monkeypatch.setattr(extension,'propose',propose)
    monkeypatch.setattr(bo,'load_plan',bo.read)
    monkeypatch.setattr(bo,'evaluate',evaluate)
    monkeypatch.setattr(extension,'native_usd_evidence',lambda *args:{'valid':True})
    monkeypatch.setattr(extension,'verify_materialized',verified)
    monkeypatch.setattr(extension,'verify_candidate',lambda bo_,folder,*args:bo.read(folder/'bo_evaluation.json'))
    with pytest.raises(RuntimeError,match='simulated interruption'):
        extension.search(bo,a,out,source,plan,actor,conditions,prepare=prepare)
    assert len(accepted)==17 and len(proposed)==18
    assert bo.read(out/'manifest.json')['ankle_quota']==policy
    pending=out/'trial_0067/proposal.json'
    before=pending.read_bytes()
    original=bo.read(pending)
    original['structure_key'][3]='a0' # first motor already at five; in coverage phase ineligible
    pending.write_text(json.dumps(original))
    before_calls=(len(proposed),len(prepared),len(accepted))
    with pytest.raises(ValueError,match='quota'):
        extension.search(bo,a,out,source,plan,actor,conditions,prepare=prepare)
    assert (len(proposed),len(prepared),len(accepted))==before_calls
    pending.write_bytes(before)
    extension.search(bo,a,out,source,plan,actor,conditions,prepare=prepare)
    assert len(proposed)==len(accepted)==50 and proposed==accepted
    assert len(prepared)==51 # only one pending candidate prepares again
    budget=bo.read(out/'budget_0100.json')
    assert budget['trials']==100
    assert budget['ankle_quota']['completed_counts']==dict(zip(allowed,[15,15,10,5,5]))
    assert len([r for r in budget['candidates'][:50] if r['structure_key'][3]=='a0'])==50
    final_calls=(len(proposed),len(prepared),len(accepted))
    extension.search(bo,a,out,source,plan,actor,conditions,prepare=prepare)
    assert (len(proposed),len(prepared),len(accepted))==final_calls

def test_quota_prefix_rejects_gap_or_observation_without_proposal(tmp_path):
    allowed=SCHEMA['ankles']
    policy=extension.ankle_quota_policy(50,100,allowed,imported=False)
    trial=tmp_path/'trial_0051';trial.mkdir()
    gate=extension.quota_gate(policy,allowed,dict.fromkeys(allowed,0),0)
    proposal=dict(trial_number=52,structure_key=[.4,.31,'k0',allowed[0]],ankle_quota=gate,
                  acquisition=dict(allowed_ankles=gate['eligible_ankles']))
    request=trial/'proposal.json'
    bo.freeze(request,proposal)
    with pytest.raises(ValueError,match='unfinished trial'):
        extension.verify_quota_prefix(bo,tmp_path,50,100,policy,allowed)
    request.unlink()
    bo.freeze(trial/'observation.json',proposal)
    with pytest.raises(ValueError,match='without its frozen proposal'):
        extension.verify_quota_prefix(bo,tmp_path,50,100,policy,allowed)
def test_legacy_quota_amendment_preserves_frozen_prefix_and_caps_future(tmp_path):
    allowed=SCHEMA['ankles']
    new=extension.ankle_quota_policy(50,100,allowed,imported=False)
    old=dict(new, maximum_per_ankle=20)
    manifest=tmp_path/'manifest.json'
    bo.freeze(manifest,dict(ankle_quota=old))
    counts=dict.fromkeys(allowed,0)
    for ordinal in range(33):
        trial=tmp_path/f'trial_{50+ordinal:04d}'; trial.mkdir()
        gate=extension.quota_gate(old,allowed,counts,ordinal)
        p=dict(trial_number=51+ordinal,structure_key=[.4,.31,'k0',gate['eligible_ankles'][0]],
               ankle_quota=gate,acquisition=dict(allowed_ankles=gate['eligible_ankles']))
        bo.freeze(trial/'proposal.json',p)
        bo.freeze(trial/'observation.json',p)
        counts[p['structure_key'][3]]+=1
    amendment=extension.quota_amendment(bo,tmp_path,50,100,old,new,allowed)
    assert amendment['effective_after_proposals']==33
    assert extension.verify_quota_prefix(bo,tmp_path,50,100,old,allowed,amendment)==counts
    for ordinal in range(33,50):
        gate=extension.quota_gate(new,allowed,counts,ordinal)
        counts[gate['eligible_ankles'][0]]+=1
    assert max(counts.values())==15
    assert bo.read(manifest)['ankle_quota']==old
    bad=tmp_path/'trial_0050/proposal.json'
    bad.write_bytes(bad.read_bytes()+b'\n')
    with pytest.raises(ValueError,match='quota'):
        extension.quota_amendment(bo,tmp_path,50,100,old,new,allowed)

def test_reweight_history_preserves_original_evidence_and_refreshes_objective(tmp_path, monkeypatch):
    from types import SimpleNamespace
    old_path = tmp_path/'old.json'
    new_path = tmp_path/'new.json'
    old_score = {'metrics': {'stairs': {'cot': {'baseline': 1, 'weight': .4}, 'rmse': {'baseline': 2, 'weight': .6}}}, 'identity': 'same'}
    new_score = {'metrics': {'stairs': {'cot': {'baseline': 1, 'weight': .6}, 'rmse': {'baseline': 2, 'weight': .4}}}, 'identity': 'same'}
    bo.freeze(old_path, old_score)
    bo.freeze(new_path, new_score)
    report = tmp_path/'report.json'
    bo.freeze(report, {'test': True})
    key = [.35,.4,'k1','a1']
    a = SimpleNamespace(scoring=new_path, history_scoring=old_path, history=tmp_path/'history')
    original = dict(design_id='d', structure_key=key, evaluation=str(report), mean_objective=.8,
                    observations=[dict(objective=.8, feasible=True)])
    evidence = dict(scoring_sha256=bo.sha(old_path), records=[dict(report=str(report),report_sha256=bo.sha(report))])
    def verified(bo_, args, *rest):
        assert args.scoring == old_path
        assert rest[-2] == old_score
        return [original], [], evidence
    monkeypatch.setattr(extension,'load_history',verified)
    monkeypatch.setattr(bo,'read_search_benchmark',lambda *args: None)
    monkeypatch.setattr(extension,'score_report',lambda *args:dict(mean_objective=.7,observations=[dict(objective=.7,feasible=True)]))
    results, obs, receipt = extension.load_reweighted_history(bo,a,None,None,None,{},new_score,{})
    assert results[0]['mean_objective']==.7 and obs[0]['objective']==.7
    assert original['mean_objective']==.8 and receipt['records']==evidence['records']
    assert receipt['source_scoring_sha256']==bo.sha(old_path)
    assert receipt['scoring_sha256']==bo.sha(new_path)
    changed = dict(new_score,identity='different')
    with pytest.raises(ValueError,match='only metric weights'):
        extension.load_reweighted_history(bo,a,None,None,None,{},changed,{})


def test_motor_pool_amendment_freezes_proposed_prefix(tmp_path):
    manifest = dict(historical_trials=120, total_trials=125,
                    allowed_ankles=SCHEMA['ankles'][:3], allowed_knees=SCHEMA['knees'][:4])
    bo.freeze(tmp_path/'manifest.json', manifest)
    for i in range(120,122):
        trial=tmp_path/f'trial_{i:04d}'; trial.mkdir()
        bo.freeze(trial/'proposal.json', dict(trial_number=i+1, structure_key=[.4,.31,'k0','a0']))
    saved=extension.motor_pool_amendment(bo,tmp_path,manifest,SCHEMA,create=True)
    assert saved['effective_after_proposals']==2
    assert extension.motor_pool_amendment(bo,tmp_path,manifest,SCHEMA)==saved
    assert saved['allowed_ankles']==SCHEMA['ankles']
    assert saved['allowed_knees']==SCHEMA['knees']
    (tmp_path/'trial_0120/proposal.json').write_text('{}')
    with pytest.raises(ValueError,match='pool amendment'):
        extension.motor_pool_amendment(bo,tmp_path,manifest,SCHEMA)

def test_explicit_motor_caps_only_count_new_observations():
    policy = extension.motor_caps_policy(SCHEMA, ['k4=10'], ['a3=10','a4=10'], 50, 100)
    assert policy == dict(knees={'k4':10}, ankles={'a3':10,'a4':10}, scope='new_committed_observations', new_trials=50)
    counts = dict(knees={'k4':10}, ankles={'a3':9,'a4':10})
    gate = extension.motor_caps_gate(policy, SCHEMA['knees'], SCHEMA['ankles'], counts)
    assert gate['eligible_knees']==SCHEMA['knees'][:-1]
    assert gate['eligible_ankles']==SCHEMA['ankles'][:-1]
    with pytest.raises(ValueError):
        extension.motor_caps_gate(policy, SCHEMA['knees'], SCHEMA['ankles'], dict(knees={'k4':11},ankles={'a3':0,'a4':0}))
    with pytest.raises(ValueError):
        extension.motor_caps_policy(SCHEMA, ['unknown=10'], [], 50, 100)


def test_zero_warmup_transition_freezes_verified_prefix(tmp_path):
    manifest = tmp_path/'manifest.json'
    bo.freeze(manifest, {'historical_trials':50})
    trial = tmp_path/'trial_0050'
    trial.mkdir()
    bo.freeze(trial/'observation.json', {'trial_number':51})
    assert extension.cutoff_for_search(bo, tmp_path, manifest, 50, 100, 52) == 52
    assert extension.cutoff_for_search(bo, tmp_path, manifest, 50, 100, None) == 52
    assert bo.candidate_settings(bo.CURRENT_PPO_ALGORITHM, 0) == dict(bo.CURRENT_PPO_SETTINGS, critic_warmup_updates=0)
    assert bo.CURRENT_PPO_SETTINGS['critic_warmup_updates'] == 0
    assert bo.candidate_settings(bo.ALL_FIXED_STD_ALGORITHM)['critic_warmup_updates'] == 10
    with pytest.raises(ValueError, match='warmup'):
        bo.candidate_settings(bo.CURRENT_PPO_ALGORITHM, 10)
    (trial/'observation.json').write_text('{}')
    with pytest.raises(ValueError):
        extension.cutoff_for_search(bo, tmp_path, manifest, 50, 100, None)


def test_fixed_terrain_panel_and_search_both_skip_critic_warmup(tmp_path):
    path = tmp_path/'manifest.json'
    bo.freeze(path, dict(original_protocol=dict(ppo_algorithm=bo.CURRENT_PPO_ALGORITHM)))
    assert extension.cutoff_for_search(bo, tmp_path, path, 50, 100, 51) == 51
    evidence = bo.read(tmp_path/'critic_warmup_transition.json')
    assert evidence['previous_warmup'] == evidence['new_warmup'] == 0


def test_zero_warmup_rejects_started_candidate(tmp_path):
    manifest = tmp_path/'manifest.json'
    bo.freeze(manifest, {})
    (tmp_path/'trial_0050'/'candidate').mkdir(parents=True)
    with pytest.raises(ValueError, match='started candidate'):
        extension.cutoff_for_search(bo, tmp_path, manifest, 50, 100, 51)


def test_resume_cannot_switch_surrogate_in_either_direction():
    frozen = {'search_surrogate': {'method': 'physical-matern'}}
    assert extension.resolve_surrogate(None, frozen) == 'physical-matern'
    assert extension.resolve_surrogate(None, {}) == 'legacy'
    with pytest.raises(ValueError, match='surrogate'):
        extension.resolve_surrogate('legacy', frozen)
    with pytest.raises(ValueError, match='surrogate'):
        extension.resolve_surrogate('physical-matern', {})
    with pytest.raises(ValueError, match='surrogate'):
        extension.resolve_surrogate('categorical-price', frozen)


@pytest.mark.parametrize('method', ['physical-matern', 'categorical-price'])
def test_formal_exact_price_candidates_51_to_100_all_skip_warmup(tmp_path, monkeypatch, method):
    a, src, plan, actor, conditions, _, _ = synthetic_initial(tmp_path, monkeypatch)
    a.surrogate, a.trials, a.no_critic_warmup_from = method, 100, 56
    a.scoring.write_text(json.dumps({'method':bo.ORIGINAL_RPO_FOUR_METRIC_METHOD}))
    monkeypatch.setattr(extension, 'exact_price_identity', lambda *args: {'method':method})
    out=tmp_path/'physical'
    out.mkdir()
    with pytest.raises(ValueError, match='51'):
        extension.search(bo, a, out, src, plan, actor, conditions)
    assert not list(out.iterdir())
    a.no_critic_warmup_from = None
    def stop(*args, **kwargs):
        raise KeyboardInterrupt
    monkeypatch.setattr(extension, 'propose', stop)
    with pytest.raises(KeyboardInterrupt):
        extension.search(bo, a, out, src, plan, actor, conditions)
    assert bo.read(out/'manifest.json')['first_zero_warmup_trial'] == 51
    assert bo.read(out/'critic_warmup_transition.json')['prefix'] == []
    for number in range(51,101):
        assert extension.trial_arguments(a, number, 51).critic_warmup_updates == 0


@pytest.mark.parametrize('number', [51, 100])
def test_physical_candidate_worker_skips_warmup_and_keeps_200_updates(tmp_path, monkeypatch, number):
    from contextlib import nullcontext
    a = extension.trial_arguments(SimpleNamespace(updates=200, gpu=0, timeout=1, resume_paused=False), number, 51)
    plan = {'teachers': {task:{'full_body_torque':True} for task in bo.TASKS}}
    key = [.3,.35,'knee','ankle']
    monkeypatch.setitem(sys.modules, 'finetune_state', SimpleNamespace(
        select_candidate=lambda original, design_id: (original, {'structure_key':key})))
    monkeypatch.setitem(sys.modules, 'robolab.rough_gpu', SimpleNamespace(
        candidates=lambda *args, **kwargs: [], query_gpus=lambda: [],
        gpu_lease=lambda *args: nullcontext(None), child_environment=lambda *args: {}))
    args_seen = []
    def capture(command, *args):
        args_seen.append(command)
        raise KeyboardInterrupt
    monkeypatch.setattr(bo, 'run_worker', capture)
    source, actor = tmp_path/'plan', tmp_path/'round5_actor'
    source.write_text('{}')
    actor.write_bytes(b'actor')
    work = tmp_path/'candidate'
    conditions = bo.read_conditions(bo.PHYSICS_CONDITIONS)
    with pytest.raises(KeyboardInterrupt):
        bo.evaluate(a, work, source, plan, actor, 'structure', conditions)
    command, = args_seen
    assert '--skip-critic-warmup' in command and command[command.index('--updates')+1] == '200'
    assert command[command.index('--student')+1] == actor
    assert bo.read(work/'manifest.json')['native_ppo_settings']['critic_warmup_updates'] == 0


def test_pre_physical_transition_receipt_still_validates(tmp_path):
    path = tmp_path/'manifest.json'
    bo.freeze(path, dict(historical_trials=50))
    extension.cutoff_for_search(bo, tmp_path, path, 50, 100, 51)
    receipt = tmp_path/'critic_warmup_transition.json'
    saved = bo.read(receipt)
    saved.update(coordinator_sha256='a30ca50b09a741f0e8a66f66872fabdadfb4c508c4dbb12af8483eb886499f30',
                 entry_sha256='20bcaa4c174016ec3502325cb74e1a154c807730e1703555692a758b967a8851')
    receipt.write_text(json.dumps(saved))
    assert extension.cutoff_for_search(bo, tmp_path, path, 50, 100, None) == 51
    saved['previous_warmup'] = 2
    receipt.write_text(json.dumps(saved))
    with pytest.raises(ValueError):
        extension.cutoff_for_search(bo, tmp_path, path, 50, 100, None)


@pytest.mark.parametrize('method', ['physical-matern', 'categorical-price'])
def test_pending_price_aware_proposal_is_reused_and_bound_to_model(tmp_path, monkeypatch, method):
    a, source, plan, actor, conditions, _, _ = synthetic_initial(tmp_path, monkeypatch)
    a.surrogate = method
    scoring = {'method': bo.ORIGINAL_RPO_FOUR_METRIC_METHOD}
    a.scoring.write_text(json.dumps(scoring))
    identity = {'method':method, 'descriptor':{'fields':['a']}}
    monkeypatch.setattr(extension, 'exact_price_identity', lambda *args: identity)
    out = tmp_path/'improved'
    out.mkdir()
    calls = []
    def propose(schema, obs, seen, seed, allowed_ankles, *, price_scoring, surrogate):
        assert price_scoring == scoring and surrogate == method
        calls.append(len(obs))
        return (.4,.33,'k4','a4'), {'surrogate':method}
    def interrupt(*args):
        raise KeyboardInterrupt
    monkeypatch.setattr(extension, 'propose', propose)
    for selected in (method, None):
        a.surrogate = selected
        with pytest.raises(KeyboardInterrupt):
            extension.search(bo, a, out, source, plan, actor, conditions, prepare=interrupt)
    assert calls == [50]
    request = out/'trial_0050/proposal.json'
    proposal = bo.read(request)
    assert proposal['search_surrogate_sha256'] == bo.digest(identity)
    proposal['search_surrogate_sha256'] = 'wrong'
    request.write_text(json.dumps(proposal))
    with pytest.raises(ValueError, match='surrogate'):
        extension.search(bo, a, out, source, plan, actor, conditions, prepare=interrupt)

def test_measurement_cache_reuses_exact_protocol_across_groups(tmp_path):
    import bo
    from bo_continuous import shared_measurement_trial
    source=tmp_path/'plan.json';source.write_text('{}')
    actor=tmp_path/'actor.pt';actor.write_bytes(b'actor')
    cache=tmp_path/'cache'
    group1=tmp_path/'g1';group1.mkdir()
    group2=tmp_path/'g2';group2.mkdir()
    group3=tmp_path/'g3';group3.mkdir()
    key=(.4,.35,'knee','ankle')
    conditions=bo.read_conditions(bo.PHYSICS_CONDITIONS)
    first=shared_measurement_trial(bo,cache,group1,key,source,actor,conditions,200)
    second=shared_measurement_trial(bo,cache,group2,key,source,actor,conditions,200)
    assert first==second
    assert bo.read(group1/'measurement_cache.json')==bo.read(group2/'measurement_cache.json')
    different=shared_measurement_trial(bo,cache,group3,(.4,.36,'knee','ankle'),source,actor,conditions,200)
    assert different!=first
    with pytest.raises(ValueError):
        shared_measurement_trial(bo,cache,group1,(.4,.36,'knee','ankle'),source,actor,conditions,200)


def test_shared_sensitivity_search_accepts_official_200hz_conditions(tmp_path, monkeypatch):
    a, source, plan, actor, _, _, _ = synthetic_initial(tmp_path, monkeypatch)
    a.surrogate = 'physical-matern'
    a.trials = 60
    a.no_ankle_quota = True
    a.measurement_cache = tmp_path/'cache'
    conditions = bo.read_conditions(bo.PHYSICS_CONDITIONS)
    monkeypatch.setattr(extension, 'scoring_protocol', lambda *args: None)
    def reached_grid(*args):
        raise KeyboardInterrupt('accepted compatible cache')
    monkeypatch.setattr(extension, 'grid_lookup', reached_grid)
    out = tmp_path/'fresh';out.mkdir()
    with pytest.raises(KeyboardInterrupt, match='accepted compatible cache'):
        extension.search(bo, a, out, source, plan, actor, conditions)
