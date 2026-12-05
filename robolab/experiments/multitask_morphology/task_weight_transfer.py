"""Read-only export and authenticated pull of the fixed-budget equal-weight observations."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import time

CONDITIONS=Path(__file__).resolve().parent/'configs/bo_conditions_physics_step.json'


def sha(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda:f.read(1<<20),b''):h.update(block)
    return h.hexdigest()


def read(path):
    return json.loads(path.read_bytes())


def digest(value):
    return hashlib.sha256(json.dumps(value,sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest()


def status(root, panel=None):
    panel = panel or root/'panel'
    scoring=root/'scoring_equal/scoring.json'
    search=root/'search_equal'
    done=sorted(search.glob('trial_*/observation.json'))
    first=search/'trial_0050/candidate/tuning/mean_reward.csv'
    ready=(panel/'measurements_completed.json').is_file() and scoring.is_file() and first.is_file()
    if ready:
        value=read(scoring)
        ready=value['task_weights']==dict.fromkeys(('stairs','backpack','run'),1/3) and len(first.read_text().splitlines())>1
    return dict(ready=ready,balanced_ready=len(done)>=10,completed=len(done),
                paused=any(p.exists() for p in (root/'USER_PAUSED',panel/'USER_PAUSED',search/'USER_PAUSED')))


def balanced(root):
    scoring=read(root/'scoring_equal/scoring.json')
    if scoring['conditions_sha256']!=digest(read(CONDITIONS)):
        raise ValueError('Balanced evaluation protocol is not the official fixed-forward protocol')
    rows=[]
    for i in range(50,60):
        trial=root/'search_equal'/f'trial_{i:04d}'
        observation=read(trial/'observation.json')
        p=Path(observation['evaluation'])
        if p.resolve()!=p or p.parent!=trial/'candidate' or observation['trial_number']!=i+1:
            raise ValueError('Balanced search observation identity differs')
        report=read(p)
        if (observation['structure_key']!=report['candidate']['structure_key']
                or report['conditions_sha256']!=scoring['conditions_sha256']
                or digest(report['conditions'])!=scoring['conditions_sha256']):
            raise ValueError('Balanced evaluation protocol differs')
        rows.append(dict(observation=observation,report_sha256=sha(p),tasks=report['pairs'][0]['tasks']))
    return dict(scoring_sha256=sha(root/'scoring_equal/scoring.json'),rows=rows)


def export(root, panel=None):
    command=os.environ.get('SSH_ORIGINAL_COMMAND','')
    if command=='status':
        print(json.dumps(status(root, panel)));return
    state=status(root, panel)
    if command=='balanced' and state['balanced_ready']:
        print(json.dumps(balanced(root),allow_nan=False));return
    raise ValueError('Invalid export request or equal-weight observations are incomplete')

def pull_file(ssh, op):
    return json.loads(subprocess.check_output(ssh+[op],timeout=600))


def wait(ssh, key, pause):
    while True:
        if pause.exists():raise KeyboardInterrupt('USER_PAUSED')
        try:
            state=pull_file(ssh,'status')
            if state[key]:return
            if state['paused']:raise RuntimeError('Source experiment paused; waiting for explicit recovery')
        except (subprocess.SubprocessError,OSError) as exc:
            print('TASK_WEIGHT_SOURCE_RETRY',str(exc)[:160],flush=True)
        time.sleep(60)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('action',choices=('export','pull-balanced'))
    p.add_argument('--common',type=Path,required=True)
    p.add_argument('--panel',type=Path,help='Verified original measurement panel path for a standalone export')
    p.add_argument('--key',type=Path)
    p.add_argument('--known-hosts',type=Path)
    p.add_argument('--output',type=Path)
    p.add_argument('--host',default='root@xn-e.suanjiayun.com')
    p.add_argument('--port',type=int,default=60767)
    a=p.parse_args()
    common=a.common.resolve()
    if a.action=='export':return export(common,a.panel.resolve() if a.panel else None)
    if not (a.key and a.known_hosts and a.output):p.error('pull-balanced requires --key, --known-hosts and --output')
    if read(common/'scoring_equal/scoring.json')['conditions_sha256']!=digest(read(CONDITIONS)):
        raise ValueError('Local equal-weight scoring does not use the official fixed-forward protocol')
    ssh=['ssh','-o','BatchMode=yes','-o','IdentitiesOnly=yes','-o','StrictHostKeyChecking=yes',
         '-o','UserKnownHostsFile='+str(a.known_hosts),'-o','ConnectTimeout=15','-o','ServerAliveInterval=15',
         '-o','ServerAliveCountMax=3','-i',str(a.key),'-p',str(a.port),a.host]
    pause=a.output.parent/'USER_PAUSED'
    def verify_balanced(value):
        if (len(value['rows'])!=10 or value['scoring_sha256']!=sha(common/'scoring_equal/scoring.json')
                or [r['observation']['trial_number'] for r in value['rows']]!=list(range(51,61))):
            raise ValueError('Balanced fixed-budget identity differs')
    if a.output.is_file():
        verify_balanced(read(a.output))
        return
    wait(ssh,'balanced_ready',pause)
    value=pull_file(ssh,'balanced')
    verify_balanced(value)
    tmp=a.output.with_suffix('.partial')
    tmp.write_text(json.dumps(value,indent=2,allow_nan=False)+'\n',encoding='utf8')
    os.replace(tmp,a.output)
    print('TASK_WEIGHT_BALANCED_60_SYNC_VERIFIED',flush=True)

if __name__=='__main__':
    main()
