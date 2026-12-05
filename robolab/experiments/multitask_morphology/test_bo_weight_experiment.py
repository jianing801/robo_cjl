"""Regression tests for both fixed 200 Hz task-weight suites."""
import json
from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
import bo
import task_weight_experiment as suite
import task_weight_transfer as transfer


def args_for(tmp_path, conditions_path, mode):
    panel=tmp_path/'restored_panel'
    panel.mkdir()
    bo.freeze(panel/'manifest.json',dict(conditions_sha256=bo.digest(bo.read_conditions(conditions_path))))
    return ['--mode',mode,'--common',str(tmp_path/'common'),'--output',str(tmp_path/'out'),
            '--root',str(tmp_path/'bank'),'--reference-python',str(tmp_path/'python'),
            '--conditions',str(conditions_path),'--panel',str(panel),'--reference',str(tmp_path/'baseline')]


@pytest.mark.parametrize('mode,count,budget',[('equal',1,100),('sensitivity',6,60)])
def test_restored_noheading_launch(tmp_path, monkeypatch, mode, count, budget):
    args=args_for(tmp_path,bo.PHYSICS_CONDITIONS,mode)
    calls=[]
    monkeypatch.setattr(bo,'main',lambda a:calls.append(('score',a)))
    def search(a):
        calls.append(('search',a))
        out=Path(a[a.index('--output')+1]);out.mkdir(parents=True,exist_ok=True)
        bo.freeze(out/f'budget_{budget:04d}.json',dict(trials=budget,candidates=[{}]*budget,best_observed=None))
    monkeypatch.setattr(suite.bo_joint,'main',search)
    suite.main(args)
    assert len(calls)==2*count
    for step,a in calls:
        if step=='score':
            assert a[a.index('--measurements-root')+1]==str((tmp_path/'restored_panel').resolve())
            assert a[a.index('--original-rpo-reference')+1]==str((tmp_path/'baseline').resolve())
        else:
            assert a[a.index('--conditions')+1]==str(bo.PHYSICS_CONDITIONS.resolve())
            assert a[a.index('--no-critic-warmup-from')+1]=='51'
            assert a[a.index('--trials')+1]==str(budget)
            assert '--no-ankle-quota' in a
            assert ('--measurement-cache' in a)==(mode=='sensitivity')


def test_noheading_rejects_cleanup_and_condition_mismatch(tmp_path):
    args=args_for(tmp_path,bo.PHYSICS_CONDITIONS,'equal')
    with pytest.raises(SystemExit):
        suite.main(args+['--cleanup-legacy'])
    archived=dict(bo.read_conditions(bo.PHYSICS_CONDITIONS),heading_control=True)
    old=tmp_path/'retired_conditions.json';bo.freeze(old,archived)
    args[args.index('--conditions')+1]=str(old)
    with pytest.raises(SystemExit):
        suite.main(args)
    assert not (tmp_path/'out').exists()


def test_balanced_export_rejects_other_condition(tmp_path):
    conditions=bo.read_conditions(bo.PHYSICS_CONDITIONS)
    conditions_hash=bo.digest(conditions)
    scoring=tmp_path/'scoring_equal';scoring.mkdir()
    bo.freeze(scoring/'scoring.json',dict(conditions_sha256=conditions_hash))
    for i in range(50,60):
        trial=tmp_path/'search_equal'/f'trial_{i:04d}'
        candidate=trial/'candidate';candidate.mkdir(parents=True)
        p=candidate/'bo_evaluation.json'
        key=[.2+i*.001,.3,'knee','ankle']
        bo.freeze(p,dict(candidate=dict(structure_key=key),conditions=conditions,
                         conditions_sha256=conditions_hash,pairs=[dict(tasks={})]))
        bo.freeze(trial/'observation.json',dict(evaluation=str(p.resolve()),trial_number=i+1,structure_key=key))
    assert len(transfer.balanced(tmp_path)['rows'])==10
    legacy=dict(conditions,heading_control=True)
    with pytest.raises(ValueError,match='official fixed-forward'):
        old=bo.read(scoring/'scoring.json');old['conditions_sha256']=bo.digest(legacy)
        (scoring/'scoring.json').write_text(json.dumps(old));transfer.balanced(tmp_path)
    (scoring/'scoring.json').write_text(json.dumps(dict(conditions_sha256=conditions_hash)))
    value=bo.read(p);value['conditions_sha256']='wrong';p.write_text(json.dumps(value))
    with pytest.raises(ValueError,match='protocol'):
        transfer.balanced(tmp_path)


def test_initial_best_does_not_abort_remaining_groups(tmp_path, monkeypatch, capsys):
    args=args_for(tmp_path,bo.PHYSICS_CONDITIONS,'sensitivity')
    monkeypatch.setattr(bo,'main',lambda a:None)
    calls=[]
    def search(a):
        out=Path(a[a.index('--output')+1]);out.mkdir(parents=True,exist_ok=True)
        rows=[dict(structure_key=[.2+i*.001,.3,'knee','ankle']) for i in range(60)]
        bo.freeze(out/'budget_0060.json',dict(trials=60,candidates=rows,best_observed=rows[9]))
        calls.append(out)
    monkeypatch.setattr(suite.bo_joint,'main',search)
    suite.main(args)
    assert len(calls)==6
    assert 'TASK_WEIGHT_GROUP_COMPLETE run_priority 10' in capsys.readouterr().out


def test_default_suite_uses_only_restored_fixed_forward_conditions(tmp_path, monkeypatch):
    args=args_for(tmp_path,bo.PHYSICS_CONDITIONS,'equal')
    i=args.index('--conditions');del args[i:i+2]
    monkeypatch.setattr(bo,'main',lambda a:None)
    def search(a):
        assert a[a.index('--conditions')+1]==str(bo.PHYSICS_CONDITIONS.resolve())
        out=Path(a[a.index('--output')+1]);out.mkdir(parents=True,exist_ok=True)
        bo.freeze(out/'budget_0100.json',dict(trials=100,candidates=[{}]*100,best_observed=None))
    monkeypatch.setattr(suite.bo_joint,'main',search)
    suite.main(args)
