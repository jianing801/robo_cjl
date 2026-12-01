"""Evaluation-only asset assembly from verified native inputs; never modifies a training bank."""
from copy import deepcopy
from pathlib import Path
import itertools
import math
import os
import sys
from uuid import uuid4

from expert_method_comparison import TASKS, structure_key, read, sha, freeze

HERE=Path(__file__).resolve().parent
REPO=HERE.parents[2]
BANK_NAMES={'stairs':'rough','backpack':'backpack','run':'amp'}


def context_with_training_bounds(row,physical,norm):
    from robolab.morphology_context import verified_raw_context
    values=verified_raw_context(row,physical)
    if norm['kind']!='training_bank_minmax_v1' or len(values)!=len(norm['minimum']) or len(values)!=len(norm['maximum']):
        raise ValueError('Frozen native context schema mismatch')
    result=[0. if hi-lo<=1e-12 else 2.*(v-lo)/(hi-lo)-1. for v,lo,hi in zip(values,norm['minimum'],norm['maximum'],strict=True)]
    if not all(math.isfinite(v) for v in result):raise ValueError('Nonfinite morphology context')
    return result


def source_check(original, candidate):
    for field in ('task_key','schema_version','context_schema','context_width','context_fields','canonical_semantic_contract',
                  'original_template_sha256','reference_contract_sha256'):
        if original[field]!=candidate[field]:raise ValueError(f'Native source identity differs: {field}')
    for field,digest in (('original_template','original_template_sha256'),('reference_contract_source','reference_contract_sha256')):
        if sha(candidate[field])!=candidate[digest]:raise ValueError(f'Changed physical dependency: {field}')
    if original['training'].get('gp_extrapolation')!=candidate['training'].get('gp_extrapolation'):
        raise ValueError('GP authorization changed')
    for key,physical in candidate['motor_pairs'].items():
        compare=lambda o: {k:v for k,v in o.items() if k!='snapshot_root'}
        if key not in original['motor_pairs'] or compare(physical)!=compare(original['motor_pairs'][key]):
            raise ValueError('Motor model identity changed: '+key)


def combine_native_rows(original,sources,*,selected=None):
    """Each source is a hash-pinned original or newly validated native bank."""
    native=deepcopy(original);native['designs']=[]
    seen=set(); wanted=set(selected) if selected is not None else None
    for source in sources:
        path=Path(source['bank'])
        if sha(path)!=source['sha256']:raise ValueError('Native source bank changed')
        bank=read(path);source_check(original,bank)
        expected=set(source['ids']); found={d['id']:d for d in bank['designs'] if d['id'] in expected}
        if set(found)!=expected:raise ValueError('Native source design missing')
        for design_id in source['ids']:
            if design_id in seen:raise ValueError('Duplicate native design source')
            seen.add(design_id);row=deepcopy(found[design_id]); physical=bank['motor_pairs'][row['pair_id']]
            # Only read asset bytes for active rows. All inactive records are bound by the source hash.
            if wanted is None or design_id in wanted:
                if sha(row['report'])!=row['report_sha256']:raise ValueError('Candidate physical report changed')
                if row.get('base_urdf') and sha(row['base_urdf'])!=row['base_urdf_sha256']:raise ValueError('Candidate base URDF changed')
                ctx=context_with_training_bounds(row,physical,original['context_normalization'])
                row['context']=ctx
            native['designs'].append(row)
    native['design_count']=len(native['designs'])
    return native


def load_verified_bank(spec,native_loader):
    """Revalidate immutable source membership and active physical contexts, without relabeling as a training grid."""
    combined=read(spec['bank']); base=Path(spec['original_bank'])
    if sha(spec['bank'])!=spec['bank_sha256'] or sha(base)!=spec['comparison_original_sha256']:
        raise ValueError('Evaluation bank or original training context changed')
    original=read(base)
    if combined['context_normalization']!=original['context_normalization']:
        raise ValueError('Comparison cannot renormalize on its test cohort')
    expected=combine_native_rows(original,spec['comparison_sources'],selected=spec['design_ids'])
    by_id={r['id']:r for r in expected['designs']}; found={r['id']:r for r in combined['designs']}
    if set(by_id)!=set(found):raise ValueError('Evaluation bank coverage changed')
    for i in spec['design_ids']:
        if found[i]!=by_id[i]:raise ValueError('Active evaluation physical context differs from source: '+i)
    return combined


def capture_return(total,trace,reward,alive,command,speed):
    import torch
    v=reward.reshape(-1).to(torch.float64)
    if v.shape!=alive.shape or not torch.isfinite(v[alive]).all():raise ValueError('Nonfinite first-episode task reward')
    expected=command.new_tensor([speed,0.,0.])
    if not torch.allclose(command[alive,:3],expected.expand(int(alive.sum()),3),atol=1e-6,rtol=0.):
        raise ValueError('Actual command changed during deterministic comparison')
    contribution=torch.where(alive,v,0.)
    total.add_(contribution)
    trace.append(contribution.detach().cpu())


def pair_config(keys,native):
    keys=[tuple(k) for k in keys]; pair=keys[0][2:]
    thigh=sorted({k[0] for k in keys});calf=sorted({k[1] for k in keys})
    if len(thigh)!=2 or len(calf)!=2 or set(keys)!=set(itertools.product(thigh,calf,[pair[0]],[pair[1]])):
        raise ValueError('Expected an exact balanced 2x2 evaluation pair')
    grid=dict(native['configuration']);grid.update(length_count=2,thigh_range_m=thigh,calf_range_m=calf,
        knee_motor_count=1,ankle_motor_count=1,knee_pool=[pair[0]],ankle_pool=[pair[1]])
    return dict(context_schema=native['context_schema'],grid=grid)


def prepare_pair(root, keys, donor_plan, gpu, reference_python, timeout):
    """Run the original native bank preparers and HHTools against a new, isolated 2x2 subset."""
    import bo
    from bo_continuous_assets import stage_artifact,_native_worker,_mesh_directory,_mesh_hashes,_base_elements
    from types import SimpleNamespace
    root=Path(root);root.mkdir(parents=True,exist_ok=True)
    specs=donor_plan['teachers']; originals={t:read(specs[t]['bank']) for t in TASKS}
    config=pair_config(keys,originals['stairs']);config_path=root/'configuration.json';freeze(config_path,config)
    keys={tuple(k) for k in keys}; template=Path(originals['stairs']['original_template']);mesh=_mesh_directory(originals['stairs'])
    mesh_hashes=_mesh_hashes(bo,originals['stairs']['designs'][0]['urdf'])
    args=SimpleNamespace(gpu=gpu,reference_device='cuda:0',timeout=timeout,output=root.parent.parent,search_root=root.parent.parent)
    paths={};records={}
    for task in TASKS:
        runtime=Path(specs[task]['runtime_dir']);repo=Path(specs[task]['code_root']).parent
        def generate(folder):
            command=[sys.executable,'-B',runtime/'prepare_bank.py','--generate-assets','--config',config_path,'--output-dir',folder]
            if task=='stairs':command+=['--template',template,'--mesh-dir',mesh]
            else:
                command+=['--rough-bank',paths['stairs']]
                if task=='backpack':command+=['--task-key','backpack']
            _native_worker(bo,args,root,repo,command,task+'_generate')
        def verify(folder):
            path=folder/'bank.json';bank=read(path);source_check(originals[task],bank)
            if {structure_key(r) for r in bank['designs']}!=keys or bank['configuration']!=config['grid']:
                raise ValueError('Generated evaluation structures do not match frozen sample')
            for row in bank['designs']:
                if sha(row['urdf'])!=row['urdf_sha256'] or sha(row['report'])!=row['report_sha256']:
                    raise ValueError('Invalid generated native asset')
                if _mesh_hashes(bo,row.get('base_urdf',row['urdf']))!=mesh_hashes:raise ValueError('Changed display mesh identity')
            return dict(bank_sha256=sha(path),ids=[r['id'] for r in bank['designs']])
        folder=stage_artifact(bo,root/'banks'/BANK_NAMES[task],generate,verify)
        path=folder/'bank.json';paths[task]=path;records[task]=dict(bank=str(path),sha256=sha(path),ids=verify(folder)['ids'])
    banks={t:read(p) for t,p in paths.items()}
    by_key={t:{structure_key(d):d for d in b['designs']} for t,b in banks.items()}
    for key in keys:
        r,p,a=[by_key[t][key] for t in TASKS]
        if not r['id']==a['id']==p['id'] or not r['urdf_sha256']==a['urdf_sha256']==p['base_urdf_sha256'] or _base_elements(r['urdf'])!=_base_elements(p['urdf']):
            raise ValueError('Native common geometry / payload attachment mismatch')
    runtime=Path(specs['run']['runtime_dir']);repo=Path(specs['run']['code_root']).parent
    def generate_refs(folder):
        command=[reference_python,'-B',runtime/'prepare_references.py','--bank',paths['run'],'--output',folder,
                 '--hhtools-root',runtime/'vendor/hhtools','--device','cuda:0','--warp-cache',root.parent.parent/'warp_reference_cache']
        _native_worker(bo,args,root,repo,command,'amp_reference_generate',gpu=True)
    def verify_refs(folder):
        path=folder/'library.json';lib=read(path)
        if lib['bank_sha256']!=sha(paths['run']) or set(lib['designs'])!=set(records['run']['ids']) or lib.get('validation_only'):
            raise ValueError('Fresh reference library not bound to exact new structures')
        # Native preparer already executes validate_library before successful exit; the merged runner validates every active clip again.
        return dict(library_sha256=sha(path))
    folder=stage_artifact(bo,root/'reference',generate_refs,verify_refs)
    ref=folder/'library.json'; result=dict(sources=records,reference=str(ref),reference_sha256=sha(ref))
    freeze(root/'complete.json',result); return result


def merged_bank(root,task,spec,sources,reference_sources):
    root=Path(root);root.mkdir(parents=True,exist_ok=True)
    original=read(spec['bank']);bank=combine_native_rows(original,sources)
    bank['kind']='expert_comparison_eval_only_v1';path=root/(BANK_NAMES[task]+'_evaluation_bank.json');freeze(path,bank)
    result=deepcopy(spec);result.update(bank=str(path),bank_sha256=sha(path),original_bank=spec['bank'],
        comparison_original_sha256=spec['bank_sha256'],comparison_sources=sources,design_ids=[d['id'] for d in bank['designs']],copies=1)
    if task=='run':
        first=deepcopy(read(spec['reference_library'])); first['designs']={}
        for source in reference_sources:
            path2=Path(source['path']);lib=read(path2)
            if sha(path2)!=source['sha256'] or lib['bank_sha256']!=source['bank_sha256']:
                raise ValueError('Changed native reference provenance')
            for field in ('joint_names','key_bodies','weights'):
                if lib[field]!=first[field]:raise ValueError('Native reference semantics changed')
            for i in source['ids']:
                if i in first['designs']:raise ValueError('Duplicate reference')
                first['designs'][i]=lib['designs'][i]
        if set(first['designs'])!=set(result['design_ids']):raise ValueError('Incomplete references for evaluation bank')
        first.update(bank_sha256=result['bank_sha256'],unique_geometry_count=len({r['geometry_key'] for r in first['designs'].values()}),comparison_sources=reference_sources)
        library=root/'reference_library.json';freeze(library,first)
        result.update(reference_library=str(library),reference_library_sha256=sha(library))
    return result
