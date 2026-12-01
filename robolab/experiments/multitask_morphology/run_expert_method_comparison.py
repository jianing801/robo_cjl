"""Resumable 100+100 morphology comparison supervisor. Existing experts are read-only."""
import argparse
from contextlib import contextmanager
from copy import deepcopy
from pathlib import Path
import itertools
import os
import sys
import time
from uuid import uuid4

HERE=Path(__file__).resolve().parent
REPO=HERE.parents[2]
SHARED=HERE/'shared_policy'
sys.path[:0]=[str(HERE),str(SHARED),str(REPO/'robolab'),str(REPO/'rsl_rl')]
from expert_method_comparison import METHODS,TASKS,SPLITS,SEED,sample_panel,structure_key,read,sha,freeze,write_reports
from expert_comparison_assets import prepare_pair,merged_bank

OFFICIAL={
 'serial': [('serial_rough','fcca6bea6adb08ced3312c739937809fbed16186cdedffe71691447790041a5f'),
            ('serial_backpack/cloud_completed_20261130','3b4045ee7a65722e2961f70677d7f459fa072b27c110db533a779b971bf82a7f'),
            ('serial_amp/cloud_completed_20261129','86169569b34b954a561ee7fc104a9761b2452f85efcd78f86aeb6bb5763683d6')],
 'spatial':[('spatial_rough_all2500_20261123_232827_057219','3835c95b5513667b040932788e54dd9fdaaf1c2735098941f2b5e83ecdab5bd2'),
            ('spatial_backpack_all2500_20261124_225331_232446','7a33641473958d78b66bec6a5d52b62f3c254e16913ffd00bd34817c3f28910b'),
            ('spatial_amp_all2500_20261122_230808_621822','9b606760cae1ee9b256167f153017129bd4a89e364ff03800ba1c391d1bd5747')],
 'hybrid':[('rough','dbbe631bf0b95d3484e9014ec98b5c9766ea080eee5fa968a3848eb40ba0275b'),
           ('backpack','095c5d11147f0c1df52539157ca49f4a3254750bf4b6fc435e9481aa22b1d259'),
           ('amp','e2116d5d173955dba8ac446825110ada24f8f96d0a3244c7708f3b510b6995d0')]
}


def pause(root):
    if (root/'USER_PAUSED').exists():raise KeyboardInterrupt('USER_PAUSED')


def log(*args):print(time.strftime('%Y-%m-%d %H:%M:%S'),*args,flush=True)


@contextmanager
def exclusive(root):
    import fcntl
    root.mkdir(parents=True,exist_ok=True)
    with (root/'controller.lock').open('a+b') as stream:
        try:fcntl.flock(stream.fileno(),fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError as error:raise RuntimeError('Comparison supervisor already running') from error
        yield


@contextmanager
def lease(args,exclude=()):
    from robolab.rough_gpu import query_gpus,candidates,gpu_lease
    root=args.output
    while True:
        pause(root)
        choices=candidates(query_gpus(),os.environ,min_free_mib=args.min_free_mib,max_utilization=args.max_utilization)
        preferred=sorted(choices,key=lambda r:(r['index'] in exclude, r['index']!=args.prefer_gpu,-r['free_mib']))
        if preferred:
            cm=gpu_lease(preferred,REPO/'robolab/logs/rpo_rough_multimorph/gpu_locks')
            try:selected=cm.__enter__()
            except RuntimeError:selected=None
            if selected:
                log('COMPARISON_GPU_LEASE',selected['index'],selected['free_mib'],selected['utilization'])
                try:yield selected
                finally:cm.__exit__(None,None,None)
                return
        log('COMPARISON_WAIT_GPU',args.min_free_mib,args.max_utilization);time.sleep(60)


def original_catalog(project,donor):
    import torch
    result={}
    for method in METHODS:
        result[method]={}
        for task,(folder,digest) in zip(TASKS,OFFICIAL[method],strict=True):
            root=project/'experts'/folder;done=read(root/'completed.json');model=Path(done['checkpoint'])
            expected=5000 if task=='run' else 12000
            if done['completed_updates']!=expected or sha(model)!=digest:
                raise ValueError(f'Wrong final model: {method}/{task}')
            if method=='hybrid' and (str(model)!=donor['teachers'][task]['checkpoint'] or digest!=donor['teachers'][task]['checkpoint_sha256']):
                raise ValueError('Formal hybrid teacher differs from distillation identity')
            state=torch.load(model,map_location='cpu',weights_only=False)
            identity=state['hybrid_identity']; bank_sha=identity['bank_sha256']
            if state['iter']!=expected-1 or identity['task']!=task or identity.get('full_bank_context_is_stable') is not True:
                raise ValueError('Native checkpoint training identity changed')
            if bank_sha!=donor['teachers'][task]['bank_sha256']:
                if (method,task)!=('serial','stairs'):raise ValueError('Wrong native training morphology bank')
                proof_path=REPO/'docs/reference/serial_morphology_comparison/rough/server_import_validation.json';proof=read(proof_path)
                if (proof['source_bank_sha256']!=bank_sha or proof['server_bank_sha256']!=donor['teachers'][task]['bank_sha256']
                    or proof['final_checkpoint_sha256']!=digest or proof['bank_design_count']!=2500 or proof['max_context_delta']>1e-9
                    or proof['server_urdf_physical_validation']['physical_digest_mismatches'] or proof['server_urdf_physical_validation']['server_urdf_sha256_mismatch']):
                    raise ValueError('Serial Rough migration proof does not establish equivalent physical inputs')
            if task=='run' and identity['reference_library_sha256']!=donor['teachers'][task]['reference_library_sha256']:
                raise ValueError('Native AMP reference training provenance changed')
            rotation=identity['configuration']['rotation'];expected_active={'serial':1,'spatial':2500,'hybrid':50}[method]
            if rotation['active_designs']!=expected_active or rotation['total_updates']!=expected:
                raise ValueError(f'Wrong method training budget or design count: {method}/{task}')
            result[method][task]=dict(checkpoint=str(model),checkpoint_sha256=digest,updates=expected,training_root=str(root),
                checkpoint_bank_sha256=bank_sha,training_identity=identity)
            del state
    return result


def verify_sources(donor):
    sys.path[:0]=[str(HERE/'engine'),str(HERE/'amp_engine')]
    from hybrid_support import source_identity
    from amp_support import source_identity as amp_identity
    # The mixed-scene extraction separates _finish_control_step and leaves rewards
    # and termination ordering intact. PPO/AMP learning code is not called here.
    permitted={'../rsl_rl/rsl_rl/algorithms/ppo_amp.py','robolab/tasks/direct/base/base_env.py',
               'robolab/tasks/manager_based/amp/amp_env.py'}
    banks={};audit={}
    for task,spec in donor['teachers'].items():
        if sha(spec['bank'])!=spec['bank_sha256']:raise ValueError('Original training bank changed')
        bank=read(spec['bank']);banks[task]=bank
        current=(amp_identity if task=='run' else source_identity)(task)
        trained=bank['training']['source_hashes'];changed={k for k in set(current)|set(trained) if current.get(k)!=trained.get(k)}
        if changed-permitted:raise ValueError(f'Unexpected native evaluator changes: {task}: {changed-permitted}')
        audit[task]=dict(trained_sources=trained,evaluation_sources=current,changed=sorted(changed))
    if len({tuple(sorted(structure_key(d) for d in b['designs'])) for b in banks.values()})!=1:
        raise ValueError('Original exact three-task training morphology libraries differ')
    return banks,audit


def sources_for(args,split,panel,donor,banks):
    rows=[r for r in panel if r['split']==split];keys={tuple(r['key']) for r in rows}
    sources={t:[] for t in TASKS};references=[]
    if split=='in_bank':
        for task,spec in donor['teachers'].items():
            ids=[d['id'] for d in banks[task]['designs'] if structure_key(d) in keys]
            if len(ids)!=100:raise ValueError('Missing known design')
            sources[task].append(dict(bank=spec['bank'],sha256=spec['bank_sha256'],ids=ids))
        amp=donor['teachers']['run']
        references.append(dict(path=amp['reference_library'],sha256=amp['reference_library_sha256'],bank_sha256=amp['bank_sha256'],ids=sources['run'][0]['ids']))
    else:
        groups={}
        for row in rows:groups.setdefault(tuple(row['key'][2:]),[]).append(row['key'])
        for index,(pair,keys) in enumerate(sorted(groups.items()),1):
            pause(args.output);path=args.output/'offgrid'/f'pair_{index:02d}'
            receipt=path/'complete.json'
            if receipt.is_file():
                result=read(receipt)
                for task,source in result['sources'].items():
                    if sha(source['bank'])!=source['sha256'] or {structure_key(d) for d in read(source['bank'])['designs']}!={tuple(k) for k in keys}:
                        raise ValueError('Previously prepared off-grid native bank changed')
                if sha(result['reference'])!=result['reference_sha256']:raise ValueError('Previously prepared off-grid reference changed')
            else:
                previous=[]
                for attempt in range(3):
                    with lease(args,previous) as gpu:
                        try:result=prepare_pair(path,keys,donor,gpu['index'],args.reference_python,args.timeout);break
                        except (RuntimeError,TimeoutError,OSError) as error:
                            previous.append(gpu['index']);log('PAIR_RETRY',index,attempt+1,repr(error))
                else:raise RuntimeError(f'Off-grid pair {index} exhausted retries')
            for task,source in result['sources'].items():sources[task].append(source)
            references.append(dict(path=result['reference'],sha256=result['reference_sha256'],bank_sha256=result['sources']['run']['sha256'],ids=result['sources']['run']['ids']))
            log('COMPARISON_OFFGRID_PROGRESS',index*4,'/ 100')
    result={task:merged_bank(args.output/'cohorts'/split,task,donor['teachers'][task],sources[task],references) for task in TASKS}
    for task,spec in result.items():
        if {structure_key(d) for d in read(spec['bank'])['designs']}!={tuple(r['key']) for r in rows}:
            raise ValueError('Combined evaluation bank differs from frozen panel')
    return result


def verified_cache_roots(spec,ids):
    result=[]
    wanted=set(ids)
    for root in map(Path,spec['asset_cache']):
        proof=root/'completed.json'
        if not proof.is_file():continue
        record=read(proof)
        if record.get('bank_sha256')!=spec['comparison_original_sha256']:continue
        result.extend(str(Path(row['usd']).parent) for row in record['assets'] if row['design'] in wanted)
    return result


def make_plan(root,batch,specs,donor,models,cache_roots):
    root.mkdir(parents=True,exist_ok=True);plan=deepcopy(donor)
    keys=[row['key'] for row in batch]
    plan['schema']['shared_structure_keys']=keys
    plan['selected_structure_keys']=keys;plan['full_common_design_count']=len(keys)
    design_ids={t:{structure_key(d):d['id'] for d in read(s['bank'])['designs']} for t,s in specs.items()}
    shared=[dict(key=k,design_ids={t:design_ids[t][tuple(k)] for t in TASKS}) for k in keys]
    shared_path=root/'shared_bank.json';freeze(shared_path,dict(kind=read(donor['shared_bank'])['kind'],structures=shared))
    plan['shared_bank']=str(shared_path);plan['shared_bank_sha256']=sha(shared_path)
    for task,spec in specs.items():
        ids=[design_ids[task][tuple(k)] for k in keys]
        native=dict(deepcopy(spec),**models[task]);native['design_ids']=ids
        native['asset_cache']=list(dict.fromkeys([*verified_cache_roots(spec,ids),*(cache_roots.get(task,[]))]))
        plan['teachers'][task]=native
    path=root/'plan.json';freeze(path,plan);return path,plan


def inspect_outputs(request,plan,batch,conditions,method):
    import torch
    rows=[];cache={}
    for task in request['tasks']:
        out=Path(request['outputs'][task]);summary=read(out/'summary.json');spec=plan['teachers'][task];ids=spec['design_ids']
        if (out/'failure.json').exists() or summary['teacher']!=spec['checkpoint_sha256'] or summary['task']!=task or summary['student'] is not None or summary['teacher_updates']!=0 or summary['seed']!=SEED or summary['steps']!=1000 or summary['design_ids']!=ids:
            raise ValueError('Unexpected or incomplete expert evaluation identity')
        audit=read(out/'randomization_audit.json')
        if audit['profile']!='nominal' or audit['strength']!=0. or audit['native_teacher_noise'] is not False or read(out/'geometry_audit.json')['verified'] is not True:
            raise ValueError('Native fixed-condition or physical geometry audit failed')
        evidence=['initial_state.pt','randomization_audit.json','geometry_audit.json','physics_audit.json','asset_cache_audit.json']
        if task=='run':
            if read(out/'reference_routing_audit.json')['verified'] is not True or summary.get('actor_normalizer_unchanged') is not True:
                raise ValueError('AMP reference/normalizer audit failed')
            evidence+=['reference_routing_audit.json','reference_cache_parity.json']
        elif task=='stairs':evidence+=['stair_start.json']
        else:evidence+=['payload_audit.json']
        proof={str(out/name):sha(out/name) for name in evidence}
        trace_file=out/'episode_rewards.pt';trace=torch.load(trace_file,map_location='cpu',weights_only=True)
        values=trace['reward']
        if trace['design_ids']!=ids or tuple(values.shape)!=(1000,len(ids)) or not torch.isfinite(values).all() or trace['step_dt']!=.02:
            raise ValueError('Incomplete per-step first-episode reward evidence')
        by_env={row['environment']:row for row in summary['rows']}
        if set(by_env)!=set(range(len(ids))):raise ValueError('Missing or duplicate native environment')
        speed=conditions['tasks'][task]['speed_mps']
        for i,selected in enumerate(batch):
            orig=by_env[i];seconds=float(orig['seconds']);steps=round(seconds/.02);distance=float(orig['forward_m'])
            total=float(values[:,i].sum())
            if (orig['design']!=ids[i] or not 1<=steps<=1000 or abs(seconds-steps*.02)>.002 or
                abs(total-orig['episode_return'])>1e-8 or torch.count_nonzero(values[steps:,i]) or not isinstance(orig['fell'],bool)):
                raise ValueError('First-episode reward/termination evidence differs')
            if task=='backpack' and abs(orig['payload_kg']-10)>1e-5:raise ValueError('Wrong actual payload')
            rows.append(dict(method=method,task=task,number=selected['number'],split=selected['split'],key=selected['key'],
                design_id=ids[i],checkpoint_sha256=spec['checkpoint_sha256'],episode_return=total,seconds=steps*.02,
                fell=orig['fell'],forward_m=distance,success=not orig['fell'] and steps==1000 and distance>=.2*speed*20,
                raw_summary=str(out/'summary.json'),raw_summary_sha256=sha(out/'summary.json'),reward_trace=str(trace_file),reward_trace_sha256=sha(trace_file),audit_sha256=proof))
        cache[task]=[r['cache'] for r in read(out/'asset_cache_audit.json') if Path(r['cache']).is_dir()]
    return rows,cache


def run_batch(args,root,batch,specs,donor,models,method,conditions,prior_caches,*,parallel=True):
    import bo
    from robolab.rough_gpu import child_environment
    accepted=root/'accepted.json'
    if accepted.is_file():
        record=read(accepted)
        for r in record['rows']:
            if sha(r['raw_summary'])!=r['raw_summary_sha256'] or sha(r['reward_trace'])!=r['reward_trace_sha256'] or any(sha(p)!=digest for p,digest in r['audit_sha256'].items()):
                raise ValueError('Accepted episode evidence changed')
        return record['rows'],record['asset_cache']
    path,plan=make_plan(root,batch,specs,donor,models,prior_caches)
    previous=[]
    # Independent fallback runs separate native processes, never treating a crash as a fall.
    tasks=[TASKS] if parallel else [(task,) for task in TASKS]
    rows=[];cache={}
    for selected in tasks:
        for retry in range(3):
            pause(args.output);attempt=root/'attempts'/uuid4().hex[:12];attempt.mkdir(parents=True)
            request=dict(tasks=list(selected),outputs={t:str(attempt/t) for t in selected},plan_sha256=sha(path),conditions_sha256=sha(args.conditions))
            req=attempt/'request.json';freeze(req,request)
            try:
                with lease(args,previous) as gpu:
                    previous.append(gpu['index'])
                    kit=f'--/renderer/activeGpu={gpu["index"]} --/physics/cudaDevice=0 --/renderer/multiGpu/enabled=false --portable-root {attempt/"portable"} --portable'
                    command=[sys.executable,'-u',HERE/'expert_comparison_worker.py','--plan',path,'--conditions',args.conditions,'--request',req,'--headless','--device','cuda:0',f'--kit_args={kit}']
                    if not parallel:
                        command[-1]=f'--kit_args=--/renderer/activeGpu={gpu["index"]} --/physics/cudaDevice=0'
                        command+=['--independent',selected[0]]
                    log('COMPARISON_BATCH_START',method,selected,batch[0]['number'],batch[-1]['number'])
                    bo.run_worker(command,attempt/'logs',child_environment(gpu,os.environ),args.timeout,args.output)
                selected_rows,assets=inspect_outputs(request,plan,batch,conditions,method)
                rows.extend(selected_rows);cache.update(assets);break
            except (RuntimeError,TimeoutError,OSError) as error:log('COMPARISON_BATCH_RETRY',retry+1,repr(error))
        else:raise RuntimeError(f'Comparison worker exhausted retries: {root}')
    receipt=dict(rows=rows,asset_cache=cache,plan_sha256=sha(path));freeze(accepted,receipt)
    log('COMPARISON_BATCH_ACCEPTED',method,len(rows),root);return rows,cache


def pilot_agreement(joint,independent):
    by={(r['task'],r['number']):r for r in independent}
    comparisons=[]
    for row in joint:
        other=by[row['task'],row['number']];delta=abs(row['episode_return']-other['episode_return'])
        # Small GPU contact nondeterminism may produce small gait-return variations.
        # Do not accept a different success/failure outcome or a large return discrepancy.
        passed=row['success']==other['success'] and row['fell']==other['fell'] and abs(row['seconds']-other['seconds'])<=.02 and delta<=max(.05,.05*abs(other['episode_return']))
        comparisons.append(dict(task=row['task'],number=row['number'],joint=row['episode_return'],independent=other['episode_return'],passed=passed))
    return dict(comparisons=comparisons,parallel_verified=all(r['passed'] for r in comparisons))


def execute(args):
    from contract import load_plan
    donor_path=args.project/'shared_plan/plan.json';donor=load_plan(donor_path)
    banks,audit=verify_sources(donor);catalog=original_catalog(args.project,donor)
    panel=sample_panel([structure_key(d) for d in banks['stairs']['designs']],seed=SEED)
    freeze(args.output/'selection.json',dict(seed=SEED,designs=panel,original_banks={t:donor['teachers'][t]['bank_sha256'] for t in TASKS}))
    freeze(args.output/'teacher_catalog.json',catalog);freeze(args.output/'native_source_audit.json',audit)
    conditions=read(HERE/'configs/bo_conditions_single_seed.json');args.conditions=args.output/'conditions.json';freeze(args.conditions,conditions)
    all_rows=[]
    for split in SPLITS:
        specs=sources_for(args,split,panel,donor,banks)
        subset=[r for r in panel if r['split']==split]
        parallel_receipt=args.output/'pilot_parity.json'
        if not parallel_receipt.is_file():
            pilot=subset[:2];root=args.output/'pilot'
            try:joint,_=run_batch(args,root/'joint',pilot,specs,donor,catalog['hybrid'],'hybrid',conditions,{},parallel=True)
            except (ValueError,RuntimeError) as error:
                joint=None;joint_error=repr(error);log('COMPARISON_JOINT_PILOT_FAILED',joint_error)
            independent,_=run_batch(args,root/'independent',pilot,specs,donor,catalog['hybrid'],'hybrid',conditions,{},parallel=False)
            freeze(parallel_receipt,pilot_agreement(joint,independent) if joint is not None else dict(parallel_verified=False,joint_error=joint_error))
        parallel=read(parallel_receipt)['parallel_verified']
        for i in range(0,len(subset),args.batch_size):
            batch=subset[i:i+args.batch_size];caches={}
            for method in METHODS:
                pause(args.output)
                folder=args.output/'evaluations'/split/f'batch_{i//args.batch_size+1:02d}'/method
                results,assets=run_batch(args,folder,batch,specs,donor,catalog[method],method,conditions,caches,parallel=parallel)
                all_rows.extend(results)
                for task,values in assets.items():caches.setdefault(task,[]).extend(values)
                log('COMPARISON_EPISODES',len(all_rows),'/ 1800')
    report=write_reports(args.output,all_rows,panel)
    freeze(args.output/'COMPLETED.json',dict(episodes=len(all_rows),statistics_sha256=sha(args.output/'statistics.json'),groups=len(report['groups']),comparisons=len(report['comparisons'])))
    log('COMPARISON_COMPLETE',len(all_rows),args.output)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--project',type=Path,default=REPO/'robolab/logs/multitask_full2500_physical_migrated')
    p.add_argument('--output',type=Path,required=True);p.add_argument('--reference-python',type=Path,default=Path(sys.prefix).parent/'amp_hhtools'/('python.exe' if os.name=='nt' else 'bin/python'))
    p.add_argument('--batch-size',type=int,default=50);p.add_argument('--prefer-gpu',type=int,default=0)
    p.add_argument('--min-free-mib',type=int,default=12288);p.add_argument('--max-utilization',type=int,default=10);p.add_argument('--timeout',type=int,default=3600)
    p.add_argument('--resume-paused',action='store_true');a=p.parse_args();a.project=a.project.resolve();a.output=a.output.resolve()
    if a.batch_size<1 or a.batch_size>50:raise ValueError('Comparison batch size must be between 1 and 50')
    with exclusive(a.output):
        if a.resume_paused and (a.output/'USER_PAUSED').exists():(a.output/'USER_PAUSED').unlink()
        pause(a.output)
        try:execute(a)
        except KeyboardInterrupt:(a.output/'USER_PAUSED').touch();raise

if __name__=='__main__':main()
