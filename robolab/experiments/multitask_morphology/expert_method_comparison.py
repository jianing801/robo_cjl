"""Frozen paired expert-training comparison. No optimization or policy updates."""
import argparse
from collections import Counter, defaultdict
import csv
import hashlib
import itertools
import json
import math
import random
from pathlib import Path
from statistics import fmean, variance, stdev

METHODS = ('serial', 'spatial', 'hybrid')
TASKS = ('stairs', 'backpack', 'run')
SPLITS = ('in_bank', 'out_of_bank')
SEED = 20261118


def structure_key(row):
    return (round(float(row['thigh_m']), 10), round(float(row['calf_m']), 10), row['knee_motor'], row['ankle_motor'])


def sample_panel(keys, seed=SEED):
    original = sorted(set(tuple(k) for k in keys))
    if len(original) != 2500 or len({k[2:] for k in original}) != 25:
        raise ValueError('Expected the exact common 2500-design full grid')
    by_pair = defaultdict(list)
    for key in original:
        by_pair[key[2:]].append(key)
    if set(map(len, by_pair.values())) != {100}:
        raise ValueError('Expected 100 length combinations per motor pair')
    original_set = set(original)
    axes = [{k[i] for k in original} for i in range(2)]
    if len(axes[0]) != 10 or len(axes[1]) != 10:
        raise ValueError('Unexpected trained length grid')
    rng = random.Random(seed)
    inside, outside = [], []
    for pair, entries in sorted(by_pair.items()):
        lengths = []
        for i, cuts in enumerate(((.2,.3,.4),(.25,.35,.45))):
            values=[]
            for lo,hi in zip(cuts,cuts[1:]):
                while True:
                    value=round(rng.uniform(lo+1e-6,hi-1e-6),10)
                    if all(abs(value-v)>1e-7 for v in axes[i]):
                        values.append(value); break
            lengths.append(values)
        for a,b in itertools.product(range(2),repeat=2):
            candidates=[k for k in entries if int(k[0]>=.3)==a and int(k[1]>=.35)==b]
            if not candidates: raise ValueError('Missing trained design stratum')
            inside.append(rng.choice(candidates))
            key=(lengths[0][a],lengths[1][b],*pair)
            if key in original_set: raise ValueError('Unseen sample collides with training bank')
            outside.append(key)
    rows=[]
    for split,keys in zip(SPLITS,(inside,outside),strict=True):
        for key in keys:
            rows.append(dict(number=len(rows)+1,split=split,key=list(key)))
    return rows


def first_episode_step(total, active, reward, done):
    return (total+reward if active else total), (active and not done)


def _test(diff, se2, df):
    from scipy.stats import t
    if se2 <= 1e-28:
        return dict(t=0. if abs(diff)<=1e-14 else None,p=1. if abs(diff)<=1e-14 else 0.,df=df,ci95=[diff,diff],degenerate=True)
    se=math.sqrt(se2); statistic=diff/se
    q=float(t.ppf(.975,df))*se
    return dict(t=statistic,p=float(2*t.sf(abs(statistic),df)),df=df,ci95=[diff-q,diff+q],degenerate=False)


def paired_welch(x,y):
    diffs=[a-b for a,b in zip(x,y,strict=True)]
    n=len(x); a,b=variance(x)/n,variance(y)/n
    den=(a*a+b*b)/(n-1)
    return dict(difference=fmean(diffs),paired=_test(fmean(diffs),variance(diffs)/n,n-1),
                welch=_test(fmean(diffs),a+b,(a+b)**2/den if den>0 else 2*n-2))


def holm(rows,field):
    ordered=sorted(rows,key=lambda r:r[field]['p']); previous=0.
    for index,row in enumerate(ordered):
        previous=max(previous,min(1.,(len(ordered)-index)*row[field]['p']))
        row[field]['holm_p']=previous


def summarize(rows,panel):
    from scipy.stats import t
    lookup={r['number']:r for r in panel}
    if len(lookup)!=200 or Counter(r['split'] for r in panel)!={'in_bank':100,'out_of_bank':100}:raise ValueError('Expected the frozen 100+100 panel')
    expected=set(itertools.product(METHODS,TASKS,lookup))
    records={}
    for row in rows:
        key=(row['method'],row['task'],row['number'])
        if key not in expected or key in records or row['split']!=lookup[row['number']]['split']:
            raise ValueError('Unknown, duplicate or incorrectly classified evaluation row')
        if any(not math.isfinite(float(row[k])) for k in ('episode_return','seconds')) or not 0<row['seconds']<=20.001 or type(row['success']) is not bool:
            raise ValueError('Invalid raw evaluation data')
        records[key]=row
    if set(records)!=expected: raise ValueError('All 1800 paired episodes must be present; no imputation')
    groups=[]; comparisons=[]
    for task,split in itertools.product(TASKS,SPLITS):
        ids=[x['number'] for x in panel if x['split']==split]
        samples={}
        for method in METHODS:
            selected=[records[method,task,i] for i in ids]
            values=[r['episode_return'] for r in selected]; samples[method]=values
            mean,sd=fmean(values),stdev(values)
            radius=float(t.ppf(.975,len(ids)-1))*sd/math.sqrt(len(ids))
            groups.append(dict(task=task,split=split,method=method,n=len(ids),mean_return=mean,sd_return=sd,
                               ci95=[mean-radius,mean+radius],success_count=sum(r['success'] for r in selected),
                               success_rate=fmean(r['success'] for r in selected),mean_seconds=fmean(r['seconds'] for r in selected)))
        for baseline in ('serial','spatial'):
            comparisons.append(dict(task=task,split=split,reference='hybrid',baseline=baseline,n=len(ids),
                                    **paired_welch(samples['hybrid'], samples[baseline])))
    for field in ('paired','welch'): holm(comparisons,field)
    return dict(groups=groups,comparisons=comparisons,primary_test='paired two-sided t-test; same morphology',
                supplementary_test='Welch independent two-sided t-test; descriptive literature comparison only',
                inference_scope='fixed trained checkpoints and sampled morphologies; not independent training seed variability')


def read(path): return json.loads(Path(path).read_text(encoding='utf8'))


def sha(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream,'sha256').hexdigest()


def freeze(path,value):
    path=Path(path); path.parent.mkdir(parents=True,exist_ok=True)
    value=json.loads(json.dumps(value,ensure_ascii=False,allow_nan=False))
    if path.exists():
        if read(path)!=value: raise ValueError(f'Frozen record differs: {path}')
        return
    tmp=path.with_suffix(path.suffix+'.tmp'); tmp.write_text(json.dumps(value,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf8'); tmp.replace(path)


def write_reports(root,rows,panel):
    root=Path(root); result=summarize(rows,panel)
    freeze(root/'statistics.json', result)
    def table(name,records):
        output=root/name
        if output.exists():return
        fields=list(dict.fromkeys(k for row in records for k in row))
        with output.open('x',encoding='utf-8-sig',newline='') as stream:
            writer=csv.DictWriter(stream,fieldnames=fields);writer.writeheader();writer.writerows(records)
    table('episodes.csv',rows); table('method_summary.csv',result['groups'])
    table('t_tests.csv',[dict(**{k:v for k,v in row.items() if k not in ('paired','welch')},
        **{f'{kind}_{k}':v for kind in ('paired','welch') for k,v in row[kind].items()}) for row in result['comparisons']])
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,ax=plt.subplots(2,3,figsize=(12,7),layout='constrained')
    for i,split in enumerate(SPLITS):
        for j,task in enumerate(TASKS):
            values=[[r['episode_return'] for r in rows if r['method']==m and r['task']==task and r['split']==split] for m in METHODS]
            try:ax[i,j].boxplot(values,tick_labels=METHODS)
            except TypeError:ax[i,j].boxplot(values,labels=METHODS)
            ax[i,j].set_title(f'{task} / {split}');ax[i,j].set_ylabel('Episode return')
    for ext in ('png','pdf','svg'): fig.savefig(root/f'episode_return.{ext}',dpi=220)
    plt.close(fig)
    fig,ax=plt.subplots(2,3,figsize=(12,7),layout='constrained')
    for i,split in enumerate(SPLITS):
        for j,task in enumerate(TASKS):
            rows2=[r for r in result['groups'] if r['task']==task and r['split']==split]
            ax[i,j].bar([r['method'] for r in rows2],[100*r['success_rate'] for r in rows2]);ax[i,j].set_ylim(0,100);ax[i,j].set_title(f'{task} / {split}');ax[i,j].set_ylabel('Success rate (%)')
    for ext in ('png','pdf','svg'): fig.savefig(root/f'success_rate.{ext}',dpi=220)
    plt.close(fig)
    return result
