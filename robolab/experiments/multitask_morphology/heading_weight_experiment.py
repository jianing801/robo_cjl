"""Run the equal-weight formal search or the six fixed-budget sensitivity searches."""
import argparse
from pathlib import Path
import shutil

import bo
import bo_joint

HERE=Path(__file__).resolve().parent
TASK_WEIGHT_CONFIG=HERE/'configs/bo_task_weights_heading.json'
METRIC_CONFIG=HERE/'configs/bo_metric_weights_heading_price005.json'


def check_pause(root):
    if (root/'USER_PAUSED').exists():
        raise KeyboardInterrupt('USER_PAUSED')


def cleanup_old_measurements(panel, common):
    """Only remove superseded evaluation artifacts after the new panel is accepted."""
    reports,_,_,conditions=bo.checked_measurement_panel(panel)
    if not conditions.get('heading_control') or len(reports)!=50:
        raise ValueError('Expected the accepted 50 heading-controlled measurements')
    manifest=bo.read(panel/'manifest.json')
    old=Path(manifest['reused_finetuned_panel']['path']).resolve()
    if old.name!='panel' or old.parent.name!='bo_round5_native_all_fixed_std_ppo200_20261127' or old==panel:
        raise ValueError('Unexpected legacy panel path')
    receipt=common/'old_measurements_pruned.json'
    if receipt.is_file():
        return
    with bo.run_lock(old):
        paths=[]
        for n,report in enumerate(reports,1):
            d=old/f'design_{n:02d}'
            actor=d/'tuning/shared_actor_finetuned.pt'
            if bo.sha(actor)!=report['student_sha256']:
                raise ValueError('Initial model differs from heading measurement')
            for target in (d/'measurements',d/'bo_evaluation.json'):
                if target.exists():
                    if target.resolve()!=target or not target.is_relative_to(old):
                        raise ValueError('Unexpected legacy result path')
                    paths.append(target)
        for target in paths:
            if target.is_dir():
                shutil.rmtree(target)
            else:
                target.unlink()
        bo.checked_measurement_panel(panel)
        bo.freeze(receipt,dict(count=50,removed_paths=[str(p) for p in paths],
                               panel_receipt_sha256=bo.sha(panel/'measurements_completed.json')))


def group_paths(mode, root, name):
    if mode=='equal':
        return root/'task_weights_equal.json',root/'scoring_equal',root/'search_equal'
    root=root/'groups'/name
    root.mkdir(parents=True,exist_ok=True)
    return root/'task_weights.json',root/'scoring',root/'search'


def run_group(a, name, weights, prepared=False):
    task_file, scoring, search=group_paths(a.mode,a.output,name)
    bo.freeze(task_file,weights)
    bo.main(['freeze-scoring','--measurements-root',str(a.panel),
             '--original-rpo-reference',str(a.reference),'--metric-profile','four',
             '--metric-weights',str(METRIC_CONFIG),'--task-weights',str(task_file),'--output',str(scoring)])
    if a.cleanup_legacy and not prepared:
        cleanup_old_measurements(a.panel,a.output)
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
    print('HEADING_WEIGHT_GROUP_START',name,weights,flush=True)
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
    print('HEADING_WEIGHT_GROUP_COMPLETE',name,best_number,flush=True)


def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--mode',choices=('equal','sensitivity'),required=True)
    p.add_argument('--common',type=Path,required=True,help='Common experiment directory for reporting and default panel/reference')
    p.add_argument('--panel',type=Path,help='Verified measurement panel, retained at its original absolute path')
    p.add_argument('--reference',type=Path,help='Verified original RPO reference, retained at its original absolute path')
    p.add_argument('--conditions',type=Path,default=bo.HEADING_PHYSICS_CONDITIONS,help='Official 200 Hz conditions (default: historical heading protocol)')
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--root',type=Path,required=True,help='Shared 2500-structure bank')
    p.add_argument('--reference-python',type=Path,required=True)
    p.add_argument('--gpu',type=int,default=0)
    p.add_argument('--cleanup-legacy',action='store_true')
    a=p.parse_args(argv)
    a.common,a.output,a.root=(v.resolve() for v in (a.common,a.output,a.root))
    a.panel=(a.panel or a.common/'panel').resolve()
    a.reference=(a.reference or a.common/'reference').resolve()
    a.conditions=a.conditions.resolve()
    conditions=bo.read_conditions(a.conditions)
    if (bo.official_conditions_path(bo.digest(conditions)) not in bo.OFFICIAL_200HZ_CONDITIONS
            or bo.read(a.panel/'manifest.json')['conditions_sha256']!=bo.digest(conditions)):
        p.error('Conditions must match the verified official 200 Hz measurement panel')
    if a.cleanup_legacy and not conditions.get('heading_control'):
        p.error('Do not prune restored no-heading measurements')
    a.output.mkdir(parents=True,exist_ok=True)
    (a.output/'warp_cache').mkdir(exist_ok=True)
    weights=bo.read(TASK_WEIGHT_CONFIG)
    groups=['equal'] if a.mode=='equal' else [k for k in weights if k!='equal']
    with bo.run_lock(a.output/'weight_suite'):
        check_pause(a.output)
        for i,name in enumerate(groups):
            run_group(a,name,weights[name],prepared=i>0)
    print('HEADING_WEIGHT_SUITE_COMPLETE',a.mode,flush=True)

if __name__=='__main__':
    main()
