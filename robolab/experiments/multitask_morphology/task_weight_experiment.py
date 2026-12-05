"""Run the equal-weight formal search or the six fixed-budget sensitivity searches."""
import argparse
from pathlib import Path

import bo
import bo_joint

HERE=Path(__file__).resolve().parent
TASK_WEIGHT_CONFIG=HERE/'configs/bo_task_weights.json'
METRIC_CONFIG=HERE/'configs/bo_metric_weights_price005.json'


def check_pause(root):
    if (root/'USER_PAUSED').exists():
        raise KeyboardInterrupt('USER_PAUSED')


def group_paths(mode, root, name):
    if mode=='equal':
        return root/'task_weights_equal.json',root/'scoring_equal',root/'search_equal'
    root=root/'groups'/name
    root.mkdir(parents=True,exist_ok=True)
    return root/'task_weights.json',root/'scoring',root/'search'


def run_group(a, name, weights):
    task_file, scoring, search=group_paths(a.mode,a.output,name)
    bo.freeze(task_file,weights)
    bo.main(['freeze-scoring','--measurements-root',str(a.panel),
             '--original-rpo-reference',str(a.reference),'--metric-profile','four',
             '--metric-weights',str(METRIC_CONFIG),'--task-weights',str(task_file),'--output',str(scoring)])
    check_pause(a.output)
    budget=100 if a.mode=='equal' else 60
    args=['search','--root',str(a.root),'--shared-continuation',str(a.root/'shared_policy_round5'),
        '--round5-reference',str(a.reference),'--conditions',str(a.conditions),
        '--updates','200','--scoring',str(scoring/'scoring.json'),'--output',str(search),
        '--trials',str(budget),'--seed','42','--surrogate','physical-matern','--no-ankle-quota',
        '--no-critic-warmup-from','51','--gpu',str(a.gpu),'--reference-python',str(a.reference_python),
        '--warp-cache',str(a.output/'warp_cache')]
    if a.mode=='sensitivity':
        args+=['--measurement-cache',str(a.output/'measurements_cache')]
    complete=search/f'budget_{budget:04d}.json'
    # Reopen through the normal verifier even for a completed group.
    print('TASK_WEIGHT_GROUP_START',name,weights,flush=True)
    bo_joint.main(args)
    result=bo.read(complete)
    if result['trials']!=budget or len(result['candidates'])!=budget:
        raise ValueError('Incomplete group budget')
    best=result['best_observed']
    best_number=None
    if best is not None:
        matches=[n for n,row in enumerate(result['candidates'],1)
                 if row['structure_key']==best['structure_key']]
        if len(matches)!=1 or ('trial_number' in best and best['trial_number']!=matches[0]):
            raise ValueError('Best observation does not match a unique budget candidate')
        best_number=matches[0]
    print('TASK_WEIGHT_GROUP_COMPLETE',name,best_number,flush=True)


def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--mode',choices=('equal','sensitivity'),required=True)
    p.add_argument('--common',type=Path,required=True,help='Common experiment directory for reporting and default panel/reference')
    p.add_argument('--panel',type=Path,help='Verified measurement panel, retained at its original absolute path')
    p.add_argument('--reference',type=Path,help='Verified original RPO reference, retained at its original absolute path')
    p.add_argument('--conditions',type=Path,default=bo.PHYSICS_CONDITIONS,help='Verified fixed-forward 200 Hz conditions')
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--root',type=Path,required=True,help='Shared 2500-structure bank')
    p.add_argument('--reference-python',type=Path,required=True)
    p.add_argument('--gpu',type=int,default=0)
    a=p.parse_args(argv)
    a.common,a.output,a.root=(v.resolve() for v in (a.common,a.output,a.root))
    a.panel=(a.panel or a.common/'panel').resolve()
    a.reference=(a.reference or a.common/'reference').resolve()
    a.conditions=a.conditions.resolve()
    conditions=bo.read_conditions(a.conditions)
    if (bo.digest(conditions)!=bo.digest(bo.read_conditions(bo.PHYSICS_CONDITIONS))
            or bo.read(a.panel/'manifest.json')['conditions_sha256']!=bo.digest(conditions)):
        p.error('Conditions must match the verified official 200 Hz measurement panel')
    a.output.mkdir(parents=True,exist_ok=True)
    (a.output/'warp_cache').mkdir(exist_ok=True)
    weights=bo.read(TASK_WEIGHT_CONFIG)
    groups=['equal'] if a.mode=='equal' else [k for k in weights if k!='equal']
    with bo.run_lock(a.output/'weight_suite'):
        check_pause(a.output)
        for name in groups:
            run_group(a,name,weights[name])
    print('TASK_WEIGHT_SUITE_COMPLETE',a.mode,flush=True)

if __name__=='__main__':
    main()
