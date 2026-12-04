"""Read-only export and authenticated pull of the completed heading panel."""
import argparse
import gzip
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import shutil
import subprocess
import sys
import tarfile
import time

MEMBERS=('panel','reference','scoring_equal','heading_normalization_reference.json')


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


def selection(root):
    for member in MEMBERS:
        p=root/member
        if not p.exists():raise ValueError('Missing bundle member '+str(p))
        paths=[p] if p.is_file() else sorted(x for x in p.rglob('*') if x.is_file())
        for x in paths:
            if x.is_symlink() or not x.resolve().is_relative_to(root):
                raise ValueError('Unexpected source link '+str(x))
            if x.suffix=='.pyc':
                continue
            if x.suffix=='.pt' and x.name!='initial_state.pt':
                raise ValueError('Unexpected binary model in measurement transfer '+str(x))
            yield x.relative_to(root).as_posix(),x


def manifest(root):
    return {name:{'sha256':sha(p),'size':p.stat().st_size} for name,p in selection(root)}


def balanced(root):
    scoring=read(root/'scoring_equal/scoring.json')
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
    if not state['ready'] or command not in ('manifest','pack'):
        raise ValueError('Invalid export request or formal search has not started')
    if command=='manifest':
        print(json.dumps(manifest(root),sort_keys=True));return
    with gzip.GzipFile(fileobj=sys.stdout.buffer,mode='wb',compresslevel=1,mtime=0) as gz:
        with tarfile.open(fileobj=gz,mode='w|',dereference=True) as archive:
            for name,p in selection(root):
                archive.add(p,arcname=name,recursive=False)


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
            print('HEADING_SOURCE_RETRY',str(exc)[:160],flush=True)
        time.sleep(60)


def verify_files(root, expected):
    actual={p.relative_to(root).as_posix() for p in root.rglob('*') if p.is_file()}
    if actual!=set(expected):raise ValueError('Transferred file set differs')
    for n,row in expected.items():
        p=root/n
        if p.resolve()!=p or p.stat().st_size!=row['size'] or sha(p)!=row['sha256']:
            raise ValueError('Transferred content differs: '+n)


def pull_panel(ssh, common, pause):
    wait(ssh,'ready',pause)
    expected=pull_file(ssh,'manifest')
    if not expected:raise ValueError('Empty heading panel')
    if common.exists():
        verify_files(common,expected)
        return
    stage=common.with_name(common.name+'.incoming')
    if stage.exists():shutil.rmtree(stage)
    stage.mkdir(parents=True)
    with subprocess.Popen(ssh+['pack'],stdout=subprocess.PIPE) as proc:
        seen=set()
        with gzip.GzipFile(fileobj=proc.stdout,mode='rb') as gz:
            with tarfile.open(fileobj=gz,mode='r|') as archive:
                for item in archive:
                    name=PurePosixPath(item.name)
                    if not item.isfile() or name.is_absolute() or '..' in name.parts or name.as_posix() not in expected or name in seen:
                        raise ValueError('Unexpected transfer entry')
                    seen.add(name)
                    path=stage/name
                    path.parent.mkdir(parents=True,exist_ok=True)
                    with archive.extractfile(item) as src,path.open('wb') as dst:shutil.copyfileobj(src,dst)
            while gz.read(1<<20):pass
        if proc.wait()!=0:raise RuntimeError('Measurement transfer failed')
    verify_files(stage,expected)
    stage.rename(common)
    print('HEADING_PANEL_SYNC_VERIFIED',len(expected),flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('action',choices=('export','pull-panel','pull-balanced'))
    p.add_argument('--common',type=Path,required=True)
    p.add_argument('--panel',type=Path,help='Verified panel path, required for a standalone restored-panel export')
    p.add_argument('--key',type=Path)
    p.add_argument('--known-hosts',type=Path)
    p.add_argument('--output',type=Path)
    a=p.parse_args()
    common=a.common.resolve()
    if a.action=='export':return export(common,a.panel.resolve() if a.panel else None)
    ssh=['ssh','-o','BatchMode=yes','-o','IdentitiesOnly=yes','-o','StrictHostKeyChecking=yes',
         '-o','UserKnownHostsFile='+str(a.known_hosts),'-o','ConnectTimeout=15','-o','ServerAliveInterval=15',
         '-o','ServerAliveCountMax=3','-i',str(a.key),'-p','60767','root@xn-e.suanjiayun.com']
    pause=a.output.parent/'USER_PAUSED'
    if a.action=='pull-panel':return pull_panel(ssh,common,pause)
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
    print('HEADING_BALANCED_60_SYNC_VERIFIED',flush=True)

if __name__=='__main__':
    main()
