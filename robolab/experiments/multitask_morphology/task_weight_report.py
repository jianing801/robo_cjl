"""Summarize all seven scenarios at exactly sixty accepted observations."""
import argparse
import csv
import json
import math
from pathlib import Path

import bo

TASKS=('stairs','backpack','run')
METRICS=('cot','forward_rmse_mps','roll_pitch_rms_rad_s','motor_total_price_cny')
NAMES=dict(equal='均衡型',stairs_priority='上楼优先',backpack_priority='负重优先',
           run_priority='跑步优先',stairs_backpack='上楼与负重优先',stairs_run='上楼与跑步优先',
           backpack_run='负重与跑步优先')


def table(path,rows):
    with path.open('w',encoding='utf-8-sig',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]))
        writer.writeheader();writer.writerows(rows)


def row(number,item,tasks,scoring):
    key=item['structure_key']
    price=bo.motor_total_price(key,scoring['motor_prices_cny'])
    result=dict(number=number,design_id=item['design_id'],thigh_mm=key[0]*1000,calf_mm=key[1]*1000,
                knee=key[2],ankle=key[3],price_cny=price,success=all(tasks[t]['status']=='success' for t in TASKS))
    costs={}
    for task in TASKS:
        raw=tasks[task].get('observed') or {}
        values=dict(cot=raw.get('absolute_mechanical_cot'),forward_rmse_mps=raw.get('forward_rmse_mps'),
                    roll_pitch_rms_rad_s=raw.get('roll_pitch_rms_rad_s'),motor_total_price_cny=price)
        for k,v in values.items():result[task+'_'+k]=v
        cost=None
        if tasks[task]['status']=='success':
            cost=sum(values[k]*scoring['metrics'][task][k]['weight']/scoring['metrics'][task][k]['baseline'] for k in METRICS)
        costs[task]=cost
        result[task+'_cost']=cost
    value=sum(scoring['task_weights'][t]*costs[t] for t in TASKS) if result['success'] else None
    official=item['mean_objective']
    if (value is None)!=(official is None) or (value is not None and not math.isclose(value,official,abs_tol=1e-10,rel_tol=0)):
        raise ValueError(f'Published observation and raw task costs differ at #{number}')
    result['objective']=official
    return result


def collect(common,root,name,balanced,panel=None):
    panel=panel or common/'panel'
    group=root/'groups'/name
    score_dir=common/'scoring_equal' if name=='equal' else group/'scoring'
    scoring=bo.read(score_dir/'scoring.json')
    if scoring['conditions_sha256']!=bo.digest(bo.read_conditions(bo.PHYSICS_CONDITIONS)):
        raise ValueError('Sensitivity report requires the official fixed-forward measurements')
    init=bo.read(score_dir/'initial_observations.json')
    if len(init['candidates'])!=50 or init['scoring_sha256']!=bo.sha(score_dir/'scoring.json'):
        raise ValueError('Wrong initial scoring')
    rows=[]
    for n,item in enumerate(init['candidates'],1):
        report=bo.read(panel/f'design_{n:02d}'/'bo_evaluation.json')
        if (report['conditions_sha256']!=scoring['conditions_sha256']
                or bo.digest(report['conditions'])!=scoring['conditions_sha256']):
            raise ValueError('Initial measurement conditions differ')
        rows.append(row(n,item,report['pairs'][0]['tasks'],scoring))
    if name=='equal':
        evidence=bo.read(balanced)
        if evidence['scoring_sha256']!=bo.sha(score_dir/'scoring.json'):
            raise ValueError('Balanced scoring hash differs')
        for n,item in enumerate(evidence['rows'],51):
            if item['observation']['trial_number']!=n:raise ValueError('Balanced trial missing')
            rows.append(row(n,item['observation'],item['tasks'],scoring))
    else:
        budget=bo.read(group/'search/budget_0060.json')
        if budget['trials']!=60 or len(budget['candidates'])!=60:
            raise ValueError('Wrong sensitivity budget')
        for n,item in enumerate(budget['candidates'][50:],51):
            obs=bo.read(group/'search'/f'trial_{n-1:04d}'/'observation.json')
            report=bo.read(Path(item['evaluation']))
            if (report['conditions_sha256']!=scoring['conditions_sha256']
                    or bo.digest(report['conditions'])!=scoring['conditions_sha256']):
                raise ValueError('Sensitivity measurement conditions differ')
            if obs['trial_number']!=n or obs['structure_key']!=item['structure_key'] or obs['mean_objective']!=item['mean_objective']:
                raise ValueError('Sensitivity observation differs')
            rows.append(row(n,item,report['pairs'][0]['tasks'],scoring))
    if len(rows)!=60 or len({r['design_id'] for r in rows})!=60:
        raise ValueError('Incomplete or duplicate fixed-budget observations')
    return rows,scoring


def chart(path,groups):
    width,height=1080,520
    x=lambda n:76+(n-1)*970/59
    vals=[r['objective'] for rows in groups.values() for r in rows if r['objective'] is not None]
    lo=min(vals)*.95;hi=max(vals)*1.03
    y=lambda v:435-(v-lo)*340/(hi-lo)
    colors=['#1b5578','#b03b31','#258758','#6b52a3','#e08a2b','#357c8b','#696969']
    parts=[f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}"><rect width="100%" height="100%" fill="white"/><g font-family="sans-serif" font-size="14" fill="#222">']
    parts.append('<text x="75" y="28" font-size="20">七种任务权重的 BO 搜索历程（各组自身评分）</text>')
    for n in (1,10,20,30,40,50,60):
        parts.append(f'<text x="{x(n):.1f}" y="460" text-anchor="middle">{n}</text>')
    for i in range(6):
        v=lo+(hi-lo)*i/5
        parts.append(f'<path d="M76,{y(v):.1f} H1046" stroke="#ddd"/><text x="65" y="{y(v)+5:.1f}" text-anchor="end">{v:.3f}</text>')
    parts.append(f'<path d="M{x(50.5):.1f},95 V435" stroke="#aaa" stroke-dasharray="4 4"/>')
    for idx,(name,rows) in enumerate(groups.items()):
        best=None;points=[]
        for r in rows:
            val=r['objective']
            if val is not None:best=val if best is None else min(best,val)
            if best is not None:points.append(f'{x(r["number"]):.2f},{y(best):.2f}')
        c=colors[idx%len(colors)]
        parts.append(f'<polyline points="{" ".join(points)}" fill="none" stroke="{c}" stroke-width="2.2"/>')
        col=idx%4;line=idx//4
        parts.append(f'<line x1="{76+240*col}" y1="{50+20*line}" x2="{100+240*col}" y2="{50+20*line}" stroke="{c}" stroke-width="3"/><text x="{108+240*col}" y="{55+20*line}">{NAMES[name]}</text>')
    parts.append('<text x="490" y="493">已评估结构编号</text><text x="18" y="290" transform="rotate(-90 18 290)">累计最低综合代价</text></g></svg>')
    path.write_text('\n'.join(parts),encoding='utf8')


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--common',type=Path,required=True)
    p.add_argument('--root',type=Path,required=True)
    p.add_argument('--panel',type=Path,help='Verified measurement panel at its original absolute path')
    p.add_argument('--balanced',type=Path,required=True)
    a=p.parse_args()
    out=a.root/'report';out.mkdir(exist_ok=True)
    groups={};best=[]
    for name in NAMES:
        rows,scoring=collect(a.common,a.root,name,a.balanced,a.panel)
        groups[name]=rows
        ranks=sorted(rows,key=lambda r:(not r['success'],r['objective'] if r['success'] else math.inf))
        table(out/(name+'_ranking.csv'),[dict(rank=i+1 if r['success'] else None,**r) for i,r in enumerate(ranks)])
        chart(out/(name+'_search.svg'),{name:rows})
        top=ranks[0]
        if not top['success']:raise ValueError('No feasible candidate in '+name)
        best.append(dict(group=NAMES[name],**{t+'_weight':scoring['task_weights'][t] for t in TASKS},
                         **top,success_count=sum(r['success'] for r in rows)))
    table(out/'七组最优结构.csv',best)
    chart(out/'七组搜索曲线.svg',groups)
    (out/'summary.json').write_text(json.dumps({'groups':7,'budget':60,'best':best},ensure_ascii=False,indent=2,allow_nan=False)+'\n',encoding='utf8')
    print('TASK_WEIGHT_SENSITIVITY_REPORT_READY',out,flush=True)

if __name__=='__main__':
    main()
