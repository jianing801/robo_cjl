"""Extend only the six frozen 60-observation sensitivity groups to 70 each."""
import argparse
import csv
from pathlib import Path

import bo
import bo_joint
from bo_continuous import (SENSITIVITY_EXTENSION_GROUPS, SENSITIVITY_EXTENSION_RECEIPT,
                           authorize_sensitivity_extension, sensitivity_extension_evidence)


def folders(output):
    return [(name, output/'groups'/name/'search') for name in SENSITIVITY_EXTENSION_GROUPS]


def report(output):
    rows=[]
    for name,work in folders(output):
        budget=bo.read(work/'budget_0070.json')
        if budget['trials']!=70 or len(budget['candidates'])!=70:
            raise ValueError('Incomplete extended budget: '+name)
        best=budget['best_observed']
        matches=[i for i,row in enumerate(budget['candidates'],1) if best and row['structure_key']==best['structure_key']]
        if len(matches)!=1:
            raise ValueError('No unique feasible best for '+name)
        n=matches[0];thigh,calf,knee,ankle=best['structure_key']
        rows.append(dict(group=name,number=n,thigh_m=thigh,calf_m=calf,knee=knee,ankle=ankle,
                         objective=best['mean_objective'],design_id=best['design_id'],
                         success_count=sum(row['mean_objective'] is not None for row in budget['candidates']),
                         original_budget_sha256=bo.sha(work/'budget_0060.json'),
                         extended_budget_sha256=bo.sha(work/'budget_0070.json'),
                         authorization_sha256=bo.sha(work/SENSITIVITY_EXTENSION_RECEIPT)))
    out=output/'report_extension_70';out.mkdir(exist_ok=True)
    bo.freeze(out/'summary.json',dict(groups=6,budget=70,additional=60,best=rows))
    csv_path=out/'best_structures.csv'
    if not csv_path.exists():
        with csv_path.open('x',encoding='utf-8-sig',newline='') as stream:
            writer=csv.DictWriter(stream,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    print('TASK_WEIGHT_EXTENSION_70_COMPLETE',out,flush=True)


def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output',required=True,type=Path,help='Existing completed six-group sensitivity root')
    p.add_argument('--root',required=True,type=Path,help='Frozen original 2500-structure bank')
    p.add_argument('--reference',required=True,type=Path,help='Frozen original RPO PPO200 reference')
    p.add_argument('--reference-python',required=True,type=Path)
    p.add_argument('--gpu',default=0,type=int)
    p.add_argument('--authorize-60-to-70',action='store_true',help='Explicitly authorize the completed-budget extension')
    p.add_argument('--verify-only',action='store_true',help='Read and verify all six prior budgets without writing or running')
    a=p.parse_args(argv);output=a.output.resolve()
    if not a.verify_only and not a.authorize_60_to_70:
        p.error('Pass --authorize-60-to-70 to run the explicitly authorized extension')
    if (output/'USER_PAUSED').exists() or any((work/'USER_PAUSED').exists() for _,work in folders(output)):
        raise KeyboardInterrupt('USER_PAUSED')
    for name,work in folders(output):
        proof=sensitivity_extension_evidence(bo,work)
        if (work/SENSITIVITY_EXTENSION_RECEIPT).exists() and bo.read(work/SENSITIVITY_EXTENSION_RECEIPT)!=proof:
            raise ValueError('Existing extension authorization changed: '+name)
        print('TASK_WEIGHT_EXTENSION_PREDECESSOR_VERIFIED',name,flush=True)
    if a.verify_only:
        return
    with bo.run_lock(output/'weight_extension_70'):
        # Authorize all six only after every source group has been verified.
        for _,work in folders(output):
            authorize_sensitivity_extension(bo,work)
        for name,work in folders(output):
            if (output/'USER_PAUSED').exists() or (work/'USER_PAUSED').exists():
                raise KeyboardInterrupt('USER_PAUSED')
            print('TASK_WEIGHT_EXTENSION_GROUP_START',name,flush=True)
            bo_joint.main(['search','--root',str(a.root.resolve()),
                '--shared-continuation',str(a.root.resolve()/'shared_policy_round5'),
                '--round5-reference',str(a.reference.resolve()),'--conditions',str(bo.PHYSICS_CONDITIONS),
                '--updates','200','--scoring',str(work.parent/'scoring/scoring.json'),'--output',str(work),
                '--trials','70','--seed','42','--surrogate','physical-matern','--no-ankle-quota',
                '--no-critic-warmup-from','51','--gpu',str(a.gpu),'--reference-python',str(a.reference_python.resolve()),
                '--warp-cache',str(output/'warp_cache'),'--measurement-cache',str(output/'measurements_cache')])
            print('TASK_WEIGHT_EXTENSION_GROUP_COMPLETE',name,flush=True)
        report(output)


if __name__=='__main__':
    main()
